"""Compare a retained hadron count with a physically connected beam history."""


def histories(competition, particle, optics, *, starts_per_family=2):
    from .beam_endpoint_grid import compare as aperture_histories
    from .short_kink import experiments as local_histories

    endpoints, seeds = aperture_histories(
        competition,
        particle,
        optics,
        receiver_screen=True,
        preserve_species=True,
        lineage_union=True,
        starts_per_family=starts_per_family,
    )
    local, local_seeds = local_histories(competition, particle)
    return endpoints, local, dict(aperture_multiplicity_seeds=seeds, local_kink_seeds=local_seeds)
