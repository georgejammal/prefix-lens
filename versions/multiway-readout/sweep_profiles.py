"""Families used for each Qwen J++ best-hit sweep, in archive order."""

NEAR_FAMILIES = {
    "row4": (
        "real",
        "other_real",
        "k2",
        "cross2",
        "cross3",
        "k4",
        "cross4",
        "center4",
        "contrast4",
    ),
    "row5": ("real", "other_real", "cross2", "center4", "contrast4"),
    "full": (
        "real",
        "other_real",
        "k2",
        "cross2",
        "k3",
        "cross3",
        "k4",
        "cross4",
        "k8",
        "cross8",
        "center4",
        "contrast4",
    ),
}

PREFIX_FAMILIES = (
    "prefix_real",
    "prefix_center",
    "prefix_change",
    "far2",
    "far3",
    "far4",
    "far8",
    "far_center4",
)


def near_folder(profile):
    return "evidence" if profile == "full" else f"evidence-{profile}"


def evidence_files(root, profile, uid):
    """Prefer the requested cache. Each subsequent cache contains all its families."""
    candidates = {
        "row5": ("row5", "row4", "full"),
        "row4": ("row4", "full"),
        "full": ("full",),
    }[profile]
    for candidate in candidates:
        path = root / near_folder(candidate) / f"{uid}.npz"
        if path.is_file():
            yield path, NEAR_FAMILIES[profile]
            break
    else:
        raise FileNotFoundError(f"Missing nearby J++ evidence for {uid} ({profile})")
    if profile == "row5":
        yield root / "prefix-evidence" / f"{uid}.npz", PREFIX_FAMILIES
