from ..fundamental import *


__all__ = [
    "rollout",
]


def rollout(
    priority_func: Callable[[tuple, list[tuple]], float],
    dimension: int,
    update_priority_threshold: int,
    timeout: float,
    start_time: float,
)-> list[tuple]:

    def _priority_func(
        current_point: tuple,
        history_points: list[tuple],
    )-> float:
        # Invalid candidates must reach the evaluator's failure path. A zero
        # fallback silently gives them the score of the constant baseline.
        value = float(priority_func(current_point, history_points))
        if not math.isfinite(value) or abs(value) > np.finfo(np.float32).max:
            raise ValueError("priority must be finite and fit in float32")
        return value

    all_vectors = np.array(list(product((0, 1, 2), repeat = dimension)), np.int32)
    capset_vectors = np.zeros((3 ** dimension, dimension), np.int32); capset_size = 0

    priorities = np.zeros((3 ** dimension, ), np.float32)
    for index, vector in enumerate(all_vectors):
        priorities[index] = _priority_func(tuple(vector), [])

    update_priority_counter = 0
    powers = 3 ** np.arange(dimension - 1, -1, -1)

    while np.any(priorities != - np.inf):
        
        if time.thread_time() - start_time > timeout:
            raise TimeoutError(f"Rollout exceeded total timeout of {timeout}s")
        
        update_priority_counter += 1
        
        max_index = np.argmax(priorities)
        new_vector = all_vectors[None, max_index]
        blocking = np.einsum('cn,n->c', (- capset_vectors[:capset_size] - new_vector) % 3, powers)
        priorities[blocking] = - np.inf
        priorities[max_index] = - np.inf
        capset_vectors[capset_size] = new_vector; capset_size += 1
        
        if update_priority_counter == update_priority_threshold:
            update_priority_counter = 0
            active_indices = np.where(priorities != -np.inf)[0]
            new_priorities = np.zeros(len(active_indices), dtype=np.float32)
            for index, vector_index in enumerate(active_indices):
                vector = all_vectors[vector_index]
                new_priorities[index] = _priority_func(
                    tuple(vector), [tuple(vector) for vector in capset_vectors[:capset_size]]
                )
            priorities[active_indices] = new_priorities
    
    return [tuple(vector) for vector in capset_vectors[:capset_size]]