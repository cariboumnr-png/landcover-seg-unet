# =========================================================================== #
#            Copyright © His Majesty the King in right of Ontario,            #
#         as represented by the Minister of Natural Resources, 2026.          #
#                                                                             #
#                      © King's Printer for Ontario, 2026.                    #
#                                                                             #
#       Licensed under the Apache License, Version 2.0 (the 'License');       #
#          you may not use this file except in compliance with the            #
#                                  License.                                   #
#                  You may obtain a copy of the License at:                   #
#                                                                             #
#                  http://www.apache.org/licenses/LICENSE-2.0                 #
#                                                                             #
#    Unless required by applicable law or agreed to in writing, software      #
#     distributed under the License is distributed on an 'AS IS' BASIS,       #
#      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        #
#                                   implied.                                  #
#       See the License for the specific language governing permissions       #
#                       and limitations under the License.                    #
# =========================================================================== #

'''Boundary contract tests for `landseg.knowledge` (ARCHITECTURE.md §4.5).'''

# standard imports
import pathlib
import unittest.mock
# third-party imports
import numpy
import pandas
import pytest
import torch
# local imports
import landseg.artifacts as artifacts
import landseg.knowledge as knowledge


# ----- taxonomy mapping and validation
def test_validate_specs_canonical_mapping_and_failures(tmp_path):
    '''
    Given: Registered Ontario tree taxonomy profiles and class mappings.
    When: Calling `validate_specs` with valid or invalid specs/roots.
    Then: Map codes to canonical indices or raise descriptive `ValueError`.
    '''
    specs = knowledge.validate_specs(
        'ontario_tree_species_grouped_profiles',
        {'1': 'SB_BLACK_SPRUCE', '2': 'PJ_JACK_PINE'},
        num_cls=2,
        knowledge_root=pathlib.Path('knowledge'),
    )
    assert specs['profile'] == 'ontario_tree_species_grouped_profiles'
    canonical = specs.get('canonical_indices')
    assert canonical == {'1': 0, '2': 3}

    with pytest.raises(ValueError, match='Taxonomy profile "invalid_prof"'):
        knowledge.validate_specs(
            'invalid_prof',
            {'1': 'SB_BLACK_SPRUCE'},
            num_cls=1,
            knowledge_root=tmp_path,
        )

    with pytest.raises(ValueError, match='Unknown taxonomy class code "SBB"'):
        knowledge.validate_specs(
            'ontario_tree_species_grouped_profiles',
            {'1': 'SBB', '2': 'PJ_JACK_PINE'},
            num_cls=2,
            knowledge_root=pathlib.Path('knowledge'),
        )

    with pytest.raises(ValueError, match='Taxonomy declares 1 classes'):
        knowledge.validate_specs(
            'ontario_tree_species_grouped_profiles',
            {'1': 'SB_BLACK_SPRUCE'},
            num_cls=2,
            knowledge_root=pathlib.Path('knowledge'),
        )

    with pytest.raises(
        ValueError,
        match='execution.knowledge_dir is not configured',
    ):
        knowledge.validate_specs(
            'ontario_tree_species_grouped_profiles',
            {'1': 'SB_BLACK_SPRUCE'},
            num_cls=1,
            knowledge_root=None,
        )


# ----- knowledge resolver
def test_resolver_similarity_matrix_metadata_and_heads(tmp_path, monkeypatch):
    '''
    Given: Persisted similarity matrix, profile metadata, and head taxonomy.
    When: Calling `resolve_similarity_matrix`, `resolve_profile_metadata`,
        and `resolve_head_knowledge`.
    Then: Load tensors/metadata cleanly and guard missing roots/profiles.
    '''
    with pytest.raises(
        FileNotFoundError,
        match='Knowledge root not configured',
    ):
        knowledge.resolve_similarity_matrix(profile='any')
    with pytest.raises(
        FileNotFoundError,
        match='Knowledge root not configured',
    ):
        knowledge.resolve_profile_metadata(profile='any')

    kroot = tmp_path / 'knowledge'
    kp = artifacts.KnowledgePaths(root=kroot)
    mat_in = torch.eye(2, dtype=torch.float32)
    artifacts.Controller[torch.Tensor](
        kp.similarity_matrix_fpath('ontario_tree_species')
    ).persist(mat_in)
    artifacts.Controller[dict](
        kp.metadata_fpath('ontario_tree_species')
    ).persist({'num_classes': 2, 'model_name': 'test_model'})

    loaded_mat = knowledge.resolve_similarity_matrix(
        profile='ontario_tree_species',
        knowledge_root=kroot,
    )
    assert torch.allclose(loaded_mat, mat_in)

    loaded_meta = knowledge.resolve_profile_metadata(
        profile='ontario_tree_species',
        knowledge_root=kroot,
    )
    assert loaded_meta['num_classes'] == 2

    with pytest.raises(artifacts.ArtifactError):
        knowledge.resolve_similarity_matrix(
            profile='non_existent_profile',
            knowledge_root=kroot,
        )

    counts = {'leadspc': [10, 20]}
    raw_taxonomy = {'leadspc': {'profile': 'ontario_tree_species'}}
    class_names = {'leadspc': ['SB', 'PJ']}
    tax_missing, sims_missing = knowledge.resolve_head_knowledge(
        counts,
        raw_taxonomy,
        class_names,
        tmp_path / 'missing',
    )
    assert tax_missing == raw_taxonomy
    assert not sims_missing

    monkeypatch.setattr(
        knowledge,
        'validate_specs',
        lambda profile, mapping, num_cls, knowledge_root: {
            'profile': profile,
            'verified': num_cls,
        },
    )
    tax_ok, sims_ok = knowledge.resolve_head_knowledge(
        counts,
        raw_taxonomy,
        class_names,
        kroot,
    )
    assert tax_ok == {
        'leadspc': {'profile': 'ontario_tree_species', 'verified': 2}
    }
    assert torch.allclose(sims_ok['leadspc'], mat_in)


# ----- embeddings and similarity alignment
@pytest.mark.parametrize('as_str', [False, True])
def test_generate_embeddings_and_matrix_artifacts(tmp_path, as_str):
    '''
    Given: A species profile CSV and mocked `SentenceTransformer` encoder.
    When: Calling `generate_embeddings_and_matrix`.
    Then: Persist aligned embeddings, symmetric similarity matrix, and meta.
    '''
    csv_path = _write_dummy_species_csv(tmp_path)
    kroot = tmp_path / ('str_knowledge' if as_str else 'path_knowledge')
    kp = artifacts.KnowledgePaths(root=kroot)

    fake_encoder = unittest.mock.MagicMock()
    fake_encoder.encode.return_value = numpy.array(
        [[1.0, 0.0], [0.0, 1.0]],
        dtype=numpy.float32,
    )
    with unittest.mock.patch(
        'sentence_transformers.SentenceTransformer',
        return_value=fake_encoder,
    ):
        knowledge.generate_embeddings_and_matrix(
            csv_path=csv_path,
            knowledge_root=str(kroot) if as_str else kroot,  # type: ignore[arg-type]
            normalize=True,
        )

    profile = 'dummy_species_profiles'
    assert kp.embeddings_fpath(profile).is_file()
    assert kp.similarity_matrix_fpath(profile).is_file()
    assert kp.metadata_fpath(profile).is_file()
    assert kp.similarity_csv_fpath(profile).is_file()

    sim_tensor = torch.load(
        kp.similarity_matrix_fpath(profile),
        weights_only=True,
    )
    assert sim_tensor.shape == (2, 2)
    assert torch.allclose(sim_tensor, torch.eye(2))

    meta = artifacts.Controller[knowledge.SpeciesEmbeddingsMetadata](
        kp.metadata_fpath(profile)
    ).fetch()
    assert meta is not None
    assert meta['num_classes'] == 2
    assert meta['key_column'] == 'group_code'


# ----- private helpers
def _write_dummy_species_csv(tmp_path: pathlib.Path) -> pathlib.Path:
    '''Create a minimal synthetic species profiles CSV.'''
    csv_file = tmp_path / 'dummy_species_profiles.csv'
    df = pandas.DataFrame({
        'group_code': ['1', '2'],
        'group_name': ['Species A', 'Species B'],
        'formatted_description': ['Description of A', 'Description of B'],
    })
    df.to_csv(csv_file, index=False)
    return csv_file
