def write_stm(path, uttid, segs, channel="1", write_empty=True):
    """STM: <file> <channel> <speaker> <begin> <end> <transcript>"""
    with open(path, "w", encoding="utf-8") as f:
        for s in sorted(segs, key=lambda x: (x.start, x.end)):
            text = " ".join(s.text.split())
            if not text and not write_empty:
                continue
            f.write(f"{uttid} {channel} {s.speaker} {s.start:.3f} {s.end:.3f} {text}\n")
