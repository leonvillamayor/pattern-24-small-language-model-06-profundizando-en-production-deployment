def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Fusiona intervalos solapados en una lista ordenada.

    Args:
        intervals: Lista de [inicio, fin] ordenada por inicio.

    Returns:
        Lista de intervalos sin solapes.

    Raises:
        ValueError: Si algún intervalo tiene fin < inicio.
    """