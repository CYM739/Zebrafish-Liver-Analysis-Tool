from config import get_config
from profiles import cpsam_v1, cpsam_v1_main, dhcl8881, he_cpsam, he_qupath

# Order = order in the method selector after the default (H&E: Cellpose-SAM first, its nuclei are better)
PROFILES = {p.NAME: p for p in (dhcl8881, cpsam_v1, cpsam_v1_main, he_cpsam, he_qupath)}
DEFAULT_PROFILE = get_config()["default_profile"]


def offered(analyses):
    """Profiles users may pick for all of these analyses (config offered_in_app), default first."""
    def ok(name):
        return set(analyses) <= set(get_config()["profiles"][name].get("offered_in_app", PROFILES[name].ANALYSES))
    return sorted(filter(ok, PROFILES), key=lambda name: name != DEFAULT_PROFILE)
