
# Copyright 3D-Speaker (https://github.com/alibaba-damo-academy/3D-Speaker). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

import os
import json
import argparse
from copy import deepcopy

parser = argparse.ArgumentParser(description='Cut out the sub-segments.')
parser.add_argument('--vad', default='', type=str, help='Input vad json')
parser.add_argument('--out_file', default='', type=str, help='output file')
parser.add_argument('--dur', default=None, type=float, help='Duration of sub-segments (default 1.5, or `chunk.dur` from --backend_conf)')
parser.add_argument('--shift', default=None, type=float, help='Shift of sub-segments (default 0.75, or `chunk.step` from --backend_conf)')
parser.add_argument('--backend_conf', default=None, type=str, help='Backends YAML; its `chunk` section sets dur/step')

def main():
    args = parser.parse_args()
    from speakerlab.diar_backends import load_backend_config
    chunk = load_backend_config(args.backend_conf).get('chunk', {})
    if args.dur is None:
        args.dur = chunk.get('dur', 1.5)
    if args.shift is None:
        args.shift = chunk.get('step', 0.75)
    with open(args.vad, 'r') as f:
        vad_json = json.load(f)
    subseg_json = {}
    print(f'[INFO]: Generate sub-segmetns...')
    for segid in vad_json:
        wavid = segid.rsplit('_', 2)[0]
        st = vad_json[segid]['start']
        ed = vad_json[segid]['stop']
        subseg_st = st
        subseg_dur = args.dur
        while subseg_st + subseg_dur < ed + args.shift:
            subseg_ed = min(subseg_st+subseg_dur, ed)
            item = deepcopy(vad_json[segid])
            item.update({
                'start': round(subseg_st, 2),
                'stop': round(subseg_ed, 2)
            })
            subsegid = wavid+'_'+str(round(subseg_st, 2))+\
                '_'+str(round(subseg_ed, 2))
            subseg_json[subsegid] = item
            subseg_st += args.shift

    dirname = os.path.dirname(args.out_file)
    os.makedirs(dirname, exist_ok=True)
    with open(args.out_file, mode='w') as f:
        json.dump(subseg_json, f, indent=2)

    msg = "Subsegments json is prepared in %s" % (args.out_file)
    print(f'[INFO]: {msg}')

if __name__ == '__main__':
    main()
