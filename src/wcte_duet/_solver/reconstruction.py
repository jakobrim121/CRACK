"""Order of the physical tests on a single event.

The initial fit is expensive. Each following stage adds or revises a named
interpretation in the same event dictionary. Temporary caches are kept only
as long as the models using them agree on the optical response.
"""

from . import cascade_profiles
from .beam.unbroken import one_event
from .light.faint_integral import active as restrict_faint
from .stages import (
    aperture_readouts,
    connected_readouts,
    endpoint_readouts,
    entrance_readouts,
    fastpost_readouts,
    flight_readouts,
    identity_readouts,
    incidence_readouts,
    inlet_readouts,
    interleave_readouts,
    interval_readouts,
    late_readouts,
    motion_readouts,
    overlay_readouts,
    refined_readouts,
    secondary_readouts,
    spectrum_readouts,
    steady_readouts,
    terminal_readouts,
)
from .stages.distinct_readouts import share as share_light
from .stages.focus_readouts import reuse as share_beam
from .views import coherent_views, outgoing_view


def _flight(event, particle, times_ns):
    """Test endpoint, continuation and delayed light before choosing a beam."""
    outgoing_view.apply_stage(event, particle)
    endpoint_readouts.apply_stage(event)
    flight_readouts.apply_stage(event, particle, times_ns)
    coherent_views.apply_stage(event, particle, times_ns)
    late_readouts.apply_stage(event, particle, times_ns)
    terminal_readouts.apply_stage(event, particle, times_ns)
    motion_readouts.apply_stage(event, particle, times_ns)


def _tracks(event, particle, times_ns, automatic, gate, pmt_ids, charges_pe, pmt_id_space):
    """Compare the charged projectile with optical secondaries and overlaps."""
    entrance_readouts.apply_stage(event, particle, times_ns)
    aperture_readouts.apply_stage(event, particle, times_ns)
    overlay_readouts.apply_stage(event, particle, times_ns)
    connected_readouts.apply_stage(
        event, particle, times_ns, gate, pmt_ids, charges_pe, pmt_id_space
    )
    identity_readouts.apply_stage(event, particle, times_ns)
    interval_readouts.apply_stage(event, particle, times_ns, automatic)


def reconstruct(
    pmt_ids,
    charges_pe,
    times_ns,
    *,
    incoming_particle,
    pmt_id_space,
    event_id,
    prompt_window_ns,
    prompt_search_ns=None,
):
    """Fit the common event once, then form the hadronic and mixed partitions."""
    automatic = prompt_window_ns is None
    with share_light(), fastpost_readouts.identical(), share_beam() as entry:
        with restrict_faint():
            gate = connected_readouts.select_gate(
                pmt_ids,
                charges_pe,
                times_ns,
                incoming_particle,
                pmt_id_space,
                prompt_window_ns,
                prompt_search_ns,
            )
            with one_event():
                # Keep a separate copy of the beam estimate while testing secondary tracks.
                with one_event():
                    event = cascade_profiles.initial_views(
                        pmt_ids,
                        charges_pe,
                        times_ns,
                        incoming_particle=incoming_particle,
                        pmt_id_space=pmt_id_space,
                        event_id=event_id,
                        prompt_window_ns=gate[0],
                    )
                    _flight(event, incoming_particle, times_ns)
                secondary_readouts.apply_stage(event, incoming_particle, times_ns)
            _tracks(
                event,
                incoming_particle,
                times_ns,
                automatic,
                gate,
                pmt_ids,
                charges_pe,
                pmt_id_space,
            )
            steady_readouts.apply_stage(event, incoming_particle, times_ns, automatic)
        spectrum_readouts.apply_stage(event, incoming_particle, times_ns, automatic)
        # Recheck the beam and competing assignments after the recoil fit.
        incidence_readouts.apply_stage(event, incoming_particle, times_ns, automatic)
        interleave_readouts.apply_stage(event, incoming_particle, times_ns, automatic)
        refined_readouts.apply_stage(event, incoming_particle, times_ns, automatic, entry)
    inlet_readouts.apply_stage(event, incoming_particle, times_ns, automatic)
    return event
