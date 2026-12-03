
from math import sqrt


def cosine_similarity(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Vectors must have equal, nonzero length")

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = sqrt(sum(x * x for x in a))
    magnitude_b = sqrt(sum(y * y for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


if __name__ == "__main__":
    print("Same direction:", cosine_similarity([3, 4], [6, 8]))
    print("Perpendicular:", cosine_similarity([1, 0], [0, 1]))
    print("Opposite:", cosine_similarity([1, 0], [-1, 0]))
