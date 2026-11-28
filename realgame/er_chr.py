"""Find and read enemy characters (ChrIns) in Elden Ring's memory, without a cheat-table code hook.

SoulsGym reads the player through WorldChrMan -> [0x10EF8] -> [0] (the player's ChrIns). Every character
instance shares the ChrIns layout used by SoulsGym's player records:
    [ChrIns + 0x190] -> module bag;  [bag + 0x00] -> data module: HP +0x138, max HP +0x13C
                                     [bag + 0x18] -> time-act module: animation id +0x20
    [ChrIns + 0x6C0] -> global position (x, z, y, angle) as 4 floats ("XZYA")
Enemy instances are reached from WorldChrMan through its character-set arrays. Their offsets move between game
patches, so instead of hard-coding them we search: follow pointers out of WorldChrMan two levels deep and keep
every object that reads like a character (plausible HP/max HP, a finite position near the player). The boss is
the candidate with the largest max HP within range (Margit has 4174 HP on a first playthrough). Run
`python -m realgame.er_chr` with the game running to list candidates and check the pick.
"""
from __future__ import annotations

import struct

import numpy as np

OFF_BAG, OFF_DATA, OFF_HP, OFF_MAXHP = 0x190, 0x00, 0x138, 0x13C
OFF_TIMEACT, OFF_ANIM, OFF_XZYA = 0x18, 0x20, 0x6C0


class Chr:
    """Reads one character instance."""

    def __init__(self, mem, addr):
        self.mem, self.addr = mem, addr
        self._data = mem._read_ptr(mem._read_ptr(addr + OFF_BAG) + OFF_DATA)
        self._ta = mem._read_ptr(mem._read_ptr(addr + OFF_BAG) + OFF_TIMEACT)

    @property
    def hp(self): return self.mem.read_int(self._data + OFF_HP)

    @hp.setter
    def hp(self, v): self.mem.write_int(self._data + OFF_HP, int(v))

    @property
    def max_hp(self): return self.mem.read_int(self._data + OFF_MAXHP)

    @property
    def animation(self): return self.mem.read_int(self._ta + OFF_ANIM)

    @property
    def xzya(self):
        return np.array(struct.unpack("<ffff", self.mem.read_bytes(self.addr + OFF_XZYA, 16)))

    @property
    def xy_yaw(self):
        x, z, y, a = self.xzya
        return np.array([x, y]), float(a)


def _plausible(mem, q, p_xy):
    try:
        c = Chr(mem, q)
        hp, mx = c.hp, c.max_hp
        if not (0 <= hp <= mx and 50 <= mx <= 200000): return None
        xy, a = c.xy_yaw
        if not (np.all(np.isfinite(xy)) and np.isfinite(a) and abs(a) <= 7.0): return None
        d = float(np.linalg.norm(xy - p_xy))
        return (q, hp, mx, d) if d < 200 else None
    except Exception:
        return None


def scan(game, span=0x20000, inner=0x4000, max_d=40.0):
    """-> list of (addr, hp, max_hp, distance) for characters near the player, player excluded."""
    mem = game.mem
    wcm = mem.bases["WorldChrMan"] if hasattr(mem, "bases") else mem.base_address("WorldChrMan")
    player = mem._read_ptr(mem._read_ptr(wcm + 0x10EF8))
    p_xy = Chr(mem, player).xy_yaw[0]
    seen, out = {player}, []

    def ptrs(base, n):
        try:
            buf = mem.read_bytes(base, n)
        except Exception:
            return []
        v = np.frombuffer(buf[: len(buf) // 8 * 8], dtype="<u8")
        return [int(x) for x in v if 0x10000 < x < 0x7FFFFFFFFFFF and x % 8 == 0]

    for p1 in set(ptrs(wcm, span)):
        for q in [p1] + list(set(ptrs(p1, inner)))[:4096]:
            if q in seen: continue
            seen.add(q)
            r = _plausible(mem, q, p_xy)
            if r and r[3] <= max_d: out.append(r)
    return sorted(out, key=lambda r: -r[2])


def find_boss(game, min_hp=1000, max_d=40.0):
    c = [r for r in scan(game, max_d=max_d) if r[2] >= min_hp]
    return Chr(game.mem, c[0][0]) if c else None


if __name__ == "__main__":
    from soulsgym.games import EldenRing
    g = EldenRing()
    for addr, hp, mx, d in scan(g)[:20]:
        c = Chr(g.mem, addr)
        print(f"0x{addr:X}  hp {hp}/{mx}  dist {d:.1f} m  anim {c.animation}")
