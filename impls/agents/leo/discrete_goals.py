from functools import partial

import jax
import jax.numpy as jnp


def get_min_and_max_env_coords(env_name):
    if env_name == "antmaze-medium-navigate-v0" or env_name == "pointmaze-medium-navigate-v0":
        return jnp.array([0.0, 0.0]), jnp.array([32.0, 32.0])
        # return jnp.array([-4.0, -4.0]), jnp.array([24.0, 24.0])
    if env_name == "antsoccer-arena-navigate-v0":
        return jnp.array([-4.0, -4.0]), jnp.array([24.0, 24.0])
    else:
        raise ValueError(f"Unknown environment name: {env_name}")

def get_goal_indices(env_name):
    if env_name == "antmaze-medium-navigate-v0" or env_name == "pointmaze-medium-navigate-v0":
        return jnp.array([0, 1]) # first two positions are X, Y
    if env_name == "antsoccer-arena-navigate-v0":
        return jnp.array([15, 16]) # ball X, Y positions
    else:
        raise ValueError(f"Unknown environment name: {env_name}")

def get_max_env_distance(env_name):
    min_coord, max_coord = get_min_and_max_env_coords(env_name)
    return jnp.linalg.norm(max_coord - min_coord)


def generate_meshgrid_points(grid_size: int, min_coord, max_coord) -> jnp.ndarray:
    # Create 1D coordinate arrays for X and Y axes using the custom bounds
    x_coords_1d = jnp.linspace(min_coord[0], max_coord[0], grid_size)
    y_coords_1d = jnp.linspace(min_coord[1], max_coord[1], grid_size)

    # Create the 2D meshgrid
    xx, yy = jnp.meshgrid(x_coords_1d, y_coords_1d)

    # Stack and reshape to get a flat list of (x, y) pairs (row-major order)
    grid_points = jnp.reshape(jnp.stack([xx, yy], axis=0), (2, -1)).T

    return grid_points


@jax.jit
def find_closest_point_index(
    coord: jnp.ndarray, grid_size: int, min_coord, max_coord
) -> jnp.ndarray:
    # Clip coord
    coord = jnp.clip(coord, min_coord, max_coord)

    range_size = max_coord - min_coord

    normalized_coord = (coord - min_coord) / range_size

    # 2. Scale by D and round to find the 2D index (i_x, i_y)
    indices_2d_raw = jnp.round(normalized_coord * (grid_size - 1)).astype(jnp.int32)

    # 3. Clamp indices to ensure they are within [0, D] (robustness against small float errors)
    D_jnp = jnp.array(grid_size, dtype=jnp.int32)
    i_x = jnp.clip(indices_2d_raw[0], 0, D_jnp)
    i_y = jnp.clip(indices_2d_raw[1], 0, D_jnp)

    # 4. Convert 2D index (i_x, i_y) to flattened 1D index (row-major: flat_index = i_y * G + i_x)
    flat_index = i_y * grid_size + i_x

    return flat_index.astype(jnp.int32)


@jax.jit
def index_to_point(index, grid_size, min_coord, max_coord):
    i_x = index % grid_size
    i_y = index // grid_size

    x = (i_x / (grid_size - 1)) * (max_coord[0] - min_coord[0]) + min_coord[0]
    y = (i_y / (grid_size - 1)) * (max_coord[1] - min_coord[1]) + min_coord[1]

    return jnp.array([x, y])


@partial(jax.jit, static_argnums=(1,))
def find_closest_point(
    coord: jnp.ndarray, grid_size: int, min_coord, max_coord
) -> jnp.ndarray:
    index = find_closest_point_index(coord, grid_size, min_coord, max_coord)
    point = index_to_point(index, grid_size, min_coord, max_coord)

    point = jax.lax.select(grid_size == 0, coord, point)

    return point


def get_all_goals(env_name, grid_size):
    num_goals = grid_size * grid_size

    min_coord, max_coord = get_min_and_max_env_coords(env_name)

    all_goals = jax.vmap(index_to_point, in_axes=(0, None, None, None))(
        jnp.arange(num_goals), grid_size, min_coord, max_coord
    )
    return all_goals


def observation_to_goal_index(env_name, state_size, grid_size, obs):
    goal = obs[state_size : state_size + 2]
    return get_goal_index(env_name, grid_size, goal)


@partial(jax.jit, static_argnums=(0, 1))
def get_goal_index(env_name, grid_size, goal):
    min_coord, max_coord = get_min_and_max_env_coords(env_name)
    return find_closest_point_index(goal, grid_size, min_coord, max_coord)


def get_all_goal_distances(position, all_goals):
    distances = jax.vmap(jnp.linalg.norm)(position[None, :] - all_goals)
    return distances


if __name__ == "__main__":
    grid_size = 5
    min_coord = jnp.array([-1.0, -1.0])
    max_coord = jnp.array([1.0, 1.0])

    point = jnp.array([0.76, -0.76])
    print(point)
    snapped_point = find_closest_point(point, grid_size, min_coord, max_coord)
    print(snapped_point)
    index = find_closest_point_index(point, grid_size, min_coord, max_coord)
    print(index)
