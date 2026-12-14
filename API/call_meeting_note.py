#!/usr/bin/env python3
"""Call the meeting_note API (meeting_note_gpu.openapi.*.yaml) and write STM + Audacity labels.

Per input <uri> (file stem) in --out_dir:
  <uri>.json   raw API response
  <uri>.stm    <uri> 1 SPK_<n> <start> <end> <o,f0,unknown> <text>
  <uri>.txt    Audacity labels: start<TAB>end<TAB>SPK_<n>: <text>

Examples:
  python call_meeting_note.py --wav meeting.wav --n_clusters 4
  python call_meeting_note.py --wav /data/wavs --out_dir out --n_clusters 4 --no_text_merge
  python call_meeting_note.py --wav wavs.list --drz '{"dover":{"weights":[0.2,0.3,0.5]}}'
  python call_meeting_note.py --from_json --wav out/   # re-convert saved responses, no API call
"""
import argparse
import glob
import json
import os
import re
import sys

AUDIO_EXT = ('.wav', '.mp3', '.flac', '.m4a', '.ogg')


def list_inputs(path, exts):
    if os.path.isdir(path):
        files = []
        for ext in exts:
            files += glob.glob(os.path.join(path, '*' + ext))
        return sorted(files)
    if path.endswith(('.list', '.lst')) or (path.endswith('.txt') and '.txt' not in exts):
        with open(path, encoding='utf-8') as f:
            return [l.strip() for l in f if l.strip()]
    return [path]


def build_drz(args):
    drz = {}
    if args.n_clusters is not None:
        drz['n_clusters'] = args.n_clusters
    if args.turn_merge:
        drz['turn_merge'] = {'enabled': True}
    if args.no_text_merge:
        drz['text_merge'] = {'enabled': False}
    if args.drz:
        extra = json.loads(args.drz)
        for k, v in extra.items():
            if isinstance(v, dict) and isinstance(drz.get(k), dict):
                drz[k].update(v)
            else:
                drz[k] = v
    return drz


def call_api(audio, args, drz):
    import requests
    url = '%s/v1/sync/%s' % (args.url.rstrip('/'), args.route)
    data = {'auto_convert': 'true'}
    if drz:
        data['drz'] = json.dumps(drz)
    with open(audio, 'rb') as f:
        r = requests.post(url, files={'file': (os.path.basename(audio), f)}, data=data, timeout=args.timeout)
    if r.status_code != 200:
        raise RuntimeError('HTTP %d: %s' % (r.status_code, r.text[:500]))
    return r.json()


def check(res):
    if res.get('error'):
        raise RuntimeError('API error: %s' % json.dumps(res['error'], ensure_ascii=False)[:1000])
    if not isinstance(res.get('result'), list):
        raise RuntimeError('no "result" in response: %s' % json.dumps(res, ensure_ascii=False)[:500])


def spk_num(seg):
    n = seg.get('speaker_number')
    if isinstance(n, int):
        return n
    m = re.search(r'(\d+)$', str(seg.get('speaker_name', '')))
    return int(m.group(1)) if m else 0


def segments(res):
    out = []
    for seg in res['result']:
        s, e = (float(x) for x in seg['segment'])
        text = ' '.join(str(seg.get('transcript') or '').split())
        out.append((s, e, spk_num(seg), text))
    return sorted(out, key=lambda x: (x[0], x[1], x[2]))


def write_outputs(uri, res, out_dir):
    segs = segments(res)
    with open(os.path.join(out_dir, uri + '.stm'), 'w', encoding='utf-8') as f:
        for s, e, n, text in segs:
            f.write('%s 1 SPK_%d %.3f %.3f <o,f0,unknown> %s\n' % (uri, n, s, e, text))
    with open(os.path.join(out_dir, uri + '.txt'), 'w', encoding='utf-8') as f:
        for s, e, n, text in segs:
            f.write('%.6f\t%.6f\tSPK_%d: %s\n' % (s, e, n, text))
    return len(segs), len({n for _, _, n, _ in segs})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--wav', required=True, help='audio file, directory, or .list file (json with --from_json)')
    p.add_argument('--out_dir', default='out')
    p.add_argument('--url', default='http://10.254.138.190:9015')
    p.add_argument('--route', default='do-voice2text_meeting_note',
                   help='route after /v1/sync/, e.g. do-voice2text_drz or a do-{stages} chain')
    p.add_argument('--n_clusters', type=int, default=None, help='number of speakers, or -1 = auto-detect (server default since 2026-12-14 API: -1)')
    p.add_argument('--no_text_merge', action='store_true', help='disable the same-speaker merge after ASR')
    p.add_argument('--turn_merge', action='store_true', help='enable the same-speaker merge before ASR')
    p.add_argument('--drz', default=None, help='extra drz overrides as a JSON string (merged on top)')
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--from_json', action='store_true', help='inputs are saved responses; no API call')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    inputs = list_inputs(args.wav, ('.json',) if args.from_json else AUDIO_EXT)
    if not inputs:
        sys.exit('no inputs found for %s' % args.wav)
    drz = build_drz(args)
    if drz and not args.from_json:
        print('drz =', json.dumps(drz))

    failed = 0
    for path in inputs:
        uri = os.path.splitext(os.path.basename(path))[0]
        stm = os.path.join(args.out_dir, uri + '.stm')
        if not args.from_json and not args.overwrite and os.path.exists(stm):
            print('[skip] %s (exists, use --overwrite)' % uri)
            continue
        try:
            if args.from_json:
                with open(path, encoding='utf-8') as f:
                    res = json.load(f)
            else:
                res = call_api(path, args, drz)
                with open(os.path.join(args.out_dir, uri + '.json'), 'w', encoding='utf-8') as f:
                    json.dump(res, f, ensure_ascii=False, indent=2)
            check(res)
            nseg, nspk = write_outputs(uri, res, args.out_dir)
            cached = any('cache/' in str(l) for l in (res.get('Logs') or []))
            print('[ok]   %s: %d segments, %d speakers%s' % (uri, nseg, nspk, ' (cached)' if cached else ''))
        except Exception as ex:
            failed += 1
            print('[fail] %s: %s' % (uri, ex), file=sys.stderr)

    print('done: %d ok, %d failed -> %s' % (len(inputs) - failed, failed, args.out_dir))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
