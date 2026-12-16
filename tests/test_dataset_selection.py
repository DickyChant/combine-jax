import pytest

from combine_jax.datasets import dataset_selection


def test_observed_cannot_be_relabelled_asimov():
    with pytest.raises(ValueError, match='labelled'):
        dataset_selection('data_obs', kind='asimov')


def test_selection_records_whether_observed_data_were_read():
    assert dataset_selection('data_obs', kind='observed') == dict(name='data_obs', kind='observed',
                                                                  observed_data_accessed=True)
    assert not dataset_selection('toys/toy_asimov', kind='asimov')['observed_data_accessed']


@pytest.mark.parametrize('name, kind', [('', 'observed'), ('data_obs', 'other')])
def test_a_name_and_a_kind_are_required(name, kind):
    with pytest.raises(ValueError):
        dataset_selection(name, kind=kind)
