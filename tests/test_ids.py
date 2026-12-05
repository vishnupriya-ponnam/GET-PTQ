import pickle

from get_ptq.data import split_names


def test_numeric_looking_ids_stay_strings(tmp_path):
    p = tmp_path / "s.pkl"
    pickle.dump({"train": {"name_list": ["000001"]}, "test": {"name_list": ["000130", "benign_130"]}}, open(p, "wb"))
    assert split_names("", "bus", "test", str(p)) == ["000130", "benign_130"]
