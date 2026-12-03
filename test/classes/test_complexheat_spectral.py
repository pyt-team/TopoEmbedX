"""Test the deterministic, convergence-safe spectral step of ComplexHeat.

These tests complement the existing ``test/classes/test_complexheat.py``
suite; they are kept in a separate module so that the pre-existing suite
remains untouched.
"""

import numpy as np
import toponetx as tnx

from topoembedx.classes.complexheat import ComplexHeat


class TestComplexHeatSpectralStep:
    """Test the deterministic and convergence-safe spectral step."""

    def test_fit_is_reproducible_with_the_same_seed(self):
        """Test that two fits with identical parameters and seed match exactly."""
        # Create a small complex
        cx = tnx.CellComplex([[1, 2, 3, 4], [3, 4, 5, 6, 7, 8]], ranks=2)

        embeddings = []
        for _ in range(2):
            # Create a ComplexHeat object
            model = ComplexHeat(dimensions=5, seed=7)

            # Fit the ComplexHeat object to the complex and get embedding for
            # nodes (using adjacency matrix A0)
            model.fit(
                cx,
                neighborhood_type="adj",
                neighborhood_dim={"rank": 0, "via_rank": -1},
            )
            embeddings.append(model.get_embedding())

        # Check that the shape of the embedding is correct
        assert embeddings[0].shape == (len(cx.nodes), 5)

        # Check that both fits produce exactly the same embedding
        assert np.array_equal(embeddings[0], embeddings[1])

    def test_fit_with_disconnected_neighborhood(self):
        """Test that a neighborhood with isolated cells does not raise."""
        # Create a complex whose rank-2 cells share no nodes, so the rank-2
        # neighborhood contains isolated cells and the normalized Laplacian
        # has repeated zero eigenvalues
        cx = tnx.CellComplex([[1, 2, 3], [4, 5, 6]], ranks=2)

        # Create a ComplexHeat object
        model = ComplexHeat(dimensions=4)

        # Fit the ComplexHeat object to the complex and get embedding for the
        # 2-cells (using adjacency matrix A2)
        model.fit(
            cx,
            neighborhood_type="adj",
            neighborhood_dim={"rank": 2, "via_rank": -1},
        )

        # Check that the shape of the embedding is correct
        assert model.get_embedding().shape == (2, 4)

        # Check that the shape of the embedding dictionary is correct
        ind = model.get_embedding(get_dict=True)
        assert len(ind) == 2
        assert set(ind) == set(cx.cells)
