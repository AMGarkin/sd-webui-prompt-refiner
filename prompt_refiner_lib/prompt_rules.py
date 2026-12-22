"""Select existing presets and separate Forge directives from natural language."""

import re


NATURAL = "Natural language (Krea / Flux / Qwen-Image / Z-Image)"
KEYWORDS = "Comma-separated keywords (SD 1.5 / SDXL)"
FAMILY_DEFAULTS = {
    "FLUX": NATURAL,
    "Krea": NATURAL,
    "Qwen-Image": NATURAL,
    "Z-Image": NATURAL,
    "Anima": "Danbooru tags (SDXL / Anima / anime)",
    "SD 1.5": KEYWORDS,
    "SDXL": KEYWORDS,
    "Other": NATURAL,
}


def image_family(checkpoint, model=None):
    """Prefer a matching Forge engine over filename hints for unloaded checkpoints."""
    if model is not None:
        if getattr(model, "is_sdxl", False):
            return "SDXL"
        if getattr(model, "is_sd1", False):
            return "SD 1.5"
        engine = type(model).__name__
        known = {"Flux": "FLUX", "Flux2": "FLUX", "Krea2": "Krea", "Anima": "Anima",
                 "QwenImage": "Qwen-Image", "QwenImage21": "Qwen-Image", "ZImage": "Z-Image"}
        if engine in known:
            return known[engine]
    name = re.split(r"[/\\]", checkpoint)[-1].lower()
    for family, pattern in (
        ("Krea", r"krea"), ("Qwen-Image", r"qwen[-_ ]?image"),
        ("Z-Image", r"z[-_ ]?image"), ("FLUX", r"flux"),
        ("Anima", r"anima(?![a-z])"), ("SDXL", r"sd[-_ ]?xl"),
        ("SD 1.5", r"sd[-_ ]?v?1[._-]?5(?!\d)"),
    ):
        if re.search(pattern, name):
            return family
    return "Other"


def preset_for(family, presets, preferred=None):
    """Resolve missing or deleted assignments against the current preset collection."""
    for name in (preferred, FAMILY_DEFAULTS[family], NATURAL):
        if name in presets:
            return name
    return next(iter(presets), None)


# Match Forge extra-network names, leaving <Picture 1> and <d>...</d> intact.
_TAG = re.compile(r"<\w+:[^<>\r\n]+>")


def split_tags(prompt):
    """Extract unique directives in order, distinguishing the initial tag group."""
    leading, trailing = [], []
    parts = []
    end = 0
    prefix = True
    for match in _TAG.finditer(prompt):
        gap = prompt[end:match.start()]
        if gap.strip(" \t\r\n,"):
            prefix = False
        # Replace each group of adjacent tags and horizontal whitespace with one space.
        gap = gap.strip(" \t")
        if gap:
            parts.append(gap)
            parts.append(" ")
        tag = match.group()
        if tag not in leading and tag not in trailing:
            (leading if prefix else trailing).append(tag)
        end = match.end()
    if not leading and not trailing:
        return prompt, leading, trailing
    parts.append(prompt[end:].lstrip(" \t"))
    text = "".join(parts)
    text = ",".join(field.rstrip(" \t") for field in text.split(","))
    text = re.sub(r",(?:[ \t]*,)+[ \t]*", ", ", text)
    return text.strip(" \t\r\n,"), leading, trailing


def restore_tags(text, leading, trailing):
    """Restore protected directives once without converting empty updates to results."""
    if not isinstance(text, str) or not text.strip() or not (leading or trailing):
        return text
    for tag in leading + trailing:
        text = text.replace(tag, "")
    return " ".join(part for part in (*leading, text.strip(), *trailing) if part)
