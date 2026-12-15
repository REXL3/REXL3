//! The Inkling-2 loop slots are planned against the device's memory, not the host's: `engine::slot_room_on`. CPU only, no pack.
//! `cargo test --locked -p gb-model --test inkling2_slot_room`

use gb_model::families::inkling2_loop::engine::slot_room_on;
use gb_model::hostmem::MemInfo;

const GIB: u64 = 1 << 30;

fn host(available_gib: u64) -> MemInfo {
    MemInfo { total: 40 * GIB, free: 2 * GIB, available: available_gib * GIB, cached: 30 * GIB }
}

#[test]
fn a_discrete_card_plans_against_its_own_free_bytes() {
    // the 3090 beside 32 GB of RAM: MemAvailable said 24.8 GiB, the card had 12 GiB
    let room = slot_room_on(12 * GIB, Some(&host(24)), false, GIB / 2, GIB);
    assert_eq!(room, 12 * GIB - GIB / 2 - GIB, "the card's free bytes, less the floor and the margin");
    // the host's figure never enlarges the room, and never shrinks it below the card's
    assert_eq!(slot_room_on(12 * GIB, Some(&host(4)), false, GIB / 2, GIB), 4 * GIB - GIB / 2 - GIB, "the smaller of the two");
    assert_eq!(slot_room_on(12 * GIB, None, false, GIB / 2, GIB), 12 * GIB - GIB / 2 - GIB, "no host figure: the card's alone");
}

#[test]
fn a_unified_memory_device_plans_against_the_host() {
    // the GB10: cudaMalloc takes page cache back on demand, so the host's MemAvailable is the figure (the card's 8 GiB does not cap it)
    let room = slot_room_on(8 * GIB, Some(&host(100)), true, 8 * GIB, GIB);
    assert_eq!(room, 91 * GIB);
    // a host figure below the floor and the margin is a room of zero, never a negative one
    assert_eq!(slot_room_on(8 * GIB, Some(&host(4)), true, 8 * GIB, GIB), 0);
}
