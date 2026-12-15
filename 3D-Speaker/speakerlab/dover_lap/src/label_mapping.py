from typing import List, Dict, Optional

from speakerlab.dover_lap.libs.utils import groupby
from speakerlab.dover_lap.libs.turn import Turn

from speakerlab.dover_lap.libs.utils import warn
from speakerlab.dover_lap.src.mapping import GreedyMap


_WARNED_NO_SPYDER = False


def _hungarian_map_cls():
    try:
        from speakerlab.dover_lap.src.mapping.hungarian import HungarianMap
    except ImportError:
        return None
    return HungarianMap


class LabelMapping:
    @classmethod
    def get_mapped_turns_list(
        cls,
        turns_list: List[List[Turn]],
        file_id: str,
        method: Optional[str] = "greedy",
        second_maximal: Optional[bool] = False,
        return_order: bool = False,
    ) -> List[List[Turn]]:
        """
        This function takes turns list from all RTTMs and applies an n-dimensional
        matching approximation algorithm to map all to a common label space.
        return_order (not upstream): also return `order`, where mapped_turns_list[i] comes from
        turns_list[order[i]] (Hungarian mapping re-sorts the systems).
        """
        input_turns_list = turns_list

        # Upstream DOVER-Lap always uses Hungarian mapping for 2 systems. It needs `spy-der`;
        # if that is not installed, 2 systems fall back to greedy mapping (with a warning).
        use_hungarian = (len(turns_list) == 2) or (method == "hungarian")
        HungarianMap = _hungarian_map_cls() if use_hungarian else None
        if use_hungarian and HungarianMap is None:
            if method == "hungarian":
                raise ImportError(
                    "label_mapping='hungarian' needs the `spy-der` package: pip install spy-der"
                )
            global _WARNED_NO_SPYDER
            if not _WARNED_NO_SPYDER:
                warn(
                    "2 systems: Hungarian mapping needs `spy-der` (pip install spy-der); "
                    "using greedy mapping instead."
                )
                _WARNED_NO_SPYDER = True
            use_hungarian = False

        if use_hungarian:
            # We replace the original turns list with one sorted by average DER
            hungarian_map = HungarianMap()
            label_mapping, weights = hungarian_map.compute_mapping(turns_list)
            turns_list = hungarian_map.sorted_turns_list

        else:
            greedy_map = GreedyMap(second_maximal=second_maximal)
            label_mapping, weights = greedy_map.compute_mapping(turns_list)

        # Get mapped speaker labels using the mapping
        mapped_turns_list = []
        for i, turns in enumerate(turns_list):
            spk_groups = {
                key: list(group)
                for key, group in groupby(turns, lambda x: x.speaker_id)
            }
            mapped_turns = []
            for spk_id in spk_groups.keys():
                new_spk_id = label_mapping[(i, spk_id)]
                for turn in spk_groups[spk_id]:
                    mapped_turns.append(
                        Turn(
                            turn.onset,
                            turn.offset,
                            speaker_id=new_spk_id,
                            file_id=file_id,
                        )
                    )
            mapped_turns_list.append(mapped_turns)

        if return_order:
            order = [next(j for j, t in enumerate(input_turns_list) if t is turns) for turns in turns_list]
            return mapped_turns_list, weights, order
        return mapped_turns_list, weights
