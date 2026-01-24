import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.encoders import GCEncoder, encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from agents.leo.leo_networks import GCActorLeo, GCValueLeo
import distrax

from agents.leo.discrete_goals import get_all_goal_distances, get_all_goals, get_goal_index, get_max_env_distance, get_goal_indices


class GCIQLLeoAgent(flax.struct.PyTreeNode):
    """Goal-conditioned implicit Q-learning (GCIQL) agent.

    This implementation supports both AWR (actor_loss='awr') and DDPG+BC (actor_loss='ddpgbc') for the actor loss.
    """

    rng: Any
    network: Any
    all_goals: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)


    def calc_leo_rewards(self, batch, ):
        """Computes the vector of rewards for leo, based on the delta of distances."""
        goal_indices = get_goal_indices(self.config['env_name'])
        solved_goals = batch['observations'][:, goal_indices]
        next_solved_goals = batch['next_observations'][:, goal_indices]
        solved_goals_2d = solved_goals[:, :2]
        next_solved_goals_2d = next_solved_goals[:, :2]

        solved_goal_indexes = jax.vmap(get_goal_index, in_axes=(None, None, 0))(
            self.config['env_name'], self.config['leo_grid_size'], solved_goals_2d
        )   
        batch_size = solved_goal_indexes.shape[0]
        all_successes = jnp.zeros((batch_size, self.all_goals.shape[0]))
        all_successes = all_successes.at[
            jnp.arange(batch_size), solved_goal_indexes
        ].set(1.0)
        
        if self.config['reward_mode'] == 'sparse':
            if self.config["gc_negative"]:
                all_successes -= 1
            return all_successes

        prev_distances = jax.vmap(get_all_goal_distances, in_axes=(0, None))(
            solved_goals_2d, self.all_goals
        )
        next_distances = jax.vmap(get_all_goal_distances, in_axes=(0, None))(
            next_solved_goals_2d, self.all_goals
        )

        distance_deltas = prev_distances - next_distances
        distance_deltas /= get_max_env_distance(self.config['env_name'])

        distance_deltas = jnp.clip(distance_deltas, a_min=-1.0, a_max=1.0)
        return distance_deltas #* 0.5 + 0.5 * (next_distances < 2)

    def value_loss(self, batch, grad_params):
        # For leo, (I think) this is the same, since we are not referring to the rewards at all. The value and Q are both batched already
        """Compute the IQL value loss."""
        q1, q2 = self.network.select('target_critic')(batch['observations'], batch['value_goals'], batch['actions'])
        q = jnp.minimum(q1, q2)
        v = self.network.select('value')(batch['observations'], batch['value_goals'], params=grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.config['expectile']).mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def critic_loss(self, batch, grad_params):
        """Compute the IQL critic loss."""
        next_v = self.network.select('value')(batch['next_observations'], batch['value_goals'])
        leo_rewards = self.calc_leo_rewards(batch)
        q = leo_rewards + jnp.expand_dims(self.config['discount'] * batch['masks'], -1) * next_v

        q1, q2 = self.network.select('critic')(
            batch['observations'], batch['value_goals'], batch['actions'], params=grad_params
        )
        critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the actor loss (AWR or DDPG+BC)."""
        num_goals = self.all_goals.shape[0]
        if self.config['actor_loss'] == 'awr':
            # AWR loss.
            v_all = self.network.select('value')(batch['observations'], batch['actor_goals'])
            q1_all, q2_all = self.network.select('critic')(batch['observations'], batch['actor_goals'], batch['actions'])
            q_all = jnp.minimum(q1_all, q2_all)
            adv = q_all - v_all

            exp_a = jnp.exp(adv * self.config['alpha'])
            exp_a = jnp.minimum(exp_a, 100.0)

            dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
            def _log_prob(scale_diag, loc, sample):
                return distrax.MultivariateNormalDiag(
                    scale_diag=scale_diag,
                    loc=loc,
                ).log_prob(sample)

            log_prob_all = jax.vmap(_log_prob, in_axes=(1, 1, None), out_axes=1)(dist._scale_diag, dist.loc, batch['actions'])
            
            actor_loss = -(exp_a * log_prob_all).mean()

            actor_info = {
                'actor_loss': actor_loss,
                'adv': adv.mean(),
                'bc_log_prob': log_prob_all.mean(),
            }
            if not self.config['discrete']:
                # compute MSE
                goal_indexes = jax.vmap(get_goal_index, (None, None, 0))(self.config["env_name"], self.config["leo_grid_size"], batch['actor_goals'][..., :2])

                def _index_single_env_action(all_action, goal_index):
                    return all_action[goal_index]
                indexed_actions = jax.vmap(_index_single_env_action, (0, 0))(dist.mode(), goal_indexes)

                actor_info.update(
                    {
                        'mse': jnp.mean((indexed_actions - batch['actions']) ** 2),
                        'std': jnp.mean(dist.scale_diag),
                    }
                )

            return actor_loss, actor_info
        elif self.config['actor_loss'] == 'ddpgbc':
            # DDPG+BC loss.
            assert not self.config['discrete']

            dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
            if self.config['const_std']:
                q_actions_all = jnp.clip(dist.mode(), -1, 1)
            else:
                q_actions_all = jnp.clip(dist.sample(seed=rng), -1, 1)

            def _log_prob(scale_diag, loc, sample):
                return distrax.MultivariateNormalDiag(
                    scale_diag=scale_diag,
                    loc=loc,
                ).log_prob(sample)

            log_prob_all = jax.vmap(_log_prob, in_axes=(1, 1, None), out_axes=1)(dist._scale_diag, dist.loc, batch['actions'])
            
            
            q_both_all_all = jax.vmap(self.network.select('critic'), (None, None, 1), out_axes=2)(batch['observations'], batch['actor_goals'], q_actions_all)
            # (n critics, batch, num_goals, num_goals)
            q_both_all = q_both_all_all[:, :, jnp.arange(num_goals), jnp.arange(num_goals)]
            q1_all, q2_all = q_both_all
            q_all = jnp.minimum(q1_all, q2_all)

            # Normalize Q values by the absolute mean to make the loss scale invariant.
            q_loss = -q_all.mean() / jax.lax.stop_gradient(jnp.abs(q_all).mean() + 1e-6)

            bc_loss = -(self.config['alpha'] * log_prob_all).mean()

            actor_loss = q_loss + bc_loss
            
            

            # compute MSE
            goal_indexes = jax.vmap(get_goal_index, (None, None, 0))(self.config["env_name"], self.config["leo_grid_size"], batch['actor_goals'][..., :2])

            def _index_single_env_action(all_action, goal_index):
                return all_action[goal_index]
            indexed_actions = jax.vmap(_index_single_env_action, (0, 0))(dist.mode(), goal_indexes)

            return actor_loss, {
                'actor_loss': actor_loss,
                'q_loss': q_loss,
                'bc_loss': bc_loss,
                'q_mean': q_all.mean(),
                'q_abs_mean': jnp.abs(q_all).mean(),
                'bc_log_prob': log_prob_all.mean(),
                'mse': jnp.mean((indexed_actions - batch['actions']) ** 2),
                'std': jnp.mean(dist.scale_diag),
            }
        else:
            raise ValueError(f'Unsupported actor loss: {self.config["actor_loss"]}')

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = value_loss + critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        assert len(goals.shape) == 1, "Must be a single goal"
        goal_index = get_goal_index(self.config["env_name"], self.config["leo_grid_size"], goals[:2])

        actions = actions[goal_index]
        if not self.config['discrete']:
            actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions. In discrete-action MDPs, this should contain the maximum action value.
            config: Configuration dictionary.
        """
        print("Leo Agent received config = ", config)
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        if config['discrete']:
            action_dim = ex_actions.max() + 1
        else:
            action_dim = ex_actions.shape[-1]

        # Define encoders.
        encoders = dict()
        if config['encoder'] is not None:
            assert False
            encoder_module = encoder_modules[config['encoder']]
            encoders['value'] = GCEncoder(concat_encoder=encoder_module())
            encoders['critic'] = GCEncoder(concat_encoder=encoder_module())
            encoders['actor'] = GCEncoder(concat_encoder=encoder_module())

        all_goals = get_all_goals(config["env_name"], config["leo_grid_size"])
        num_goals = all_goals.shape[0]

        # Define value and actor networks.
        value_def = GCValueLeo(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            ensemble=False,
            gc_encoder=encoders.get('value'),
            num_goals=num_goals,
            activation_fn=(config['value_activation'])
        )

        if config['discrete']:
            assert False
            critic_def = GCDiscreteCritic(
                hidden_dims=config['value_hidden_dims'],
                layer_norm=config['layer_norm'],
                ensemble=True,
                gc_encoder=encoders.get('critic'),
                action_dim=action_dim,
            )
        else:
            critic_def = GCValueLeo(
                hidden_dims=config['value_hidden_dims'],
                layer_norm=config['layer_norm'],
                ensemble=True,
                gc_encoder=encoders.get('critic'),
                num_goals=num_goals,
                activation_fn=config['value_activation']
            )

        if config['discrete']:
            assert False
            actor_def = GCDiscreteActor(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                gc_encoder=encoders.get('actor'),
            )
        else:
            actor_def = GCActorLeo(
                hidden_dims=config['actor_hidden_dims'],
                action_dim=action_dim,
                state_dependent_std=False,
                const_std=config['const_std'],
                gc_encoder=encoders.get('actor'),
                num_goals=num_goals
            )

        network_info = dict(
            value=(value_def, (ex_observations, ex_goals)),
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config), all_goals=all_goals)


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='gciql_leo',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            expectile=0.9,  # IQL expectile.
            actor_loss='ddpgbc',  # Actor loss type ('awr' or 'ddpgbc').
            alpha=0.3,  # Temperature in AWR or BC coefficient in DDPG+BC.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
            # Dataset hyperparameters.
            dataset_class='GCDataset',  # Dataset class name.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            # gc_negative=True,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.
            gc_negative=False, # michael: change to false so sigmoid makes sense.
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.

            leo_grid_size=8,
            reward_mode='sparse',
            value_activation="sigmoid"
        )
    )
    return config
