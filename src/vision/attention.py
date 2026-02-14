def attention_score(yaw, pitch, ear, yaw_ok=18, pitch_ok=15):
    # Simple rule-based: centered head + eyes open => high attention
    head = 100
    head -= min(60, abs(yaw) * (60 / yaw_ok))
    head -= min(40, abs(pitch) * (40 / pitch_ok))

    eye = 100 if ear > 0.20 else 40
    score = 0.7 * head + 0.3 * eye
    return int(max(0, min(100, score)))
