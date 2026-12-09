extends Node3D
# Souls Arena: a lock-on 3D boss fight in a walled courtyard, built for training agents.
# Knight (player) vs a giant skeleton warrior (boss). Animated CC0 models (KayKit), hitboxes follow the
# animated weapons (blade segment vs body capsule), souls rules: rolls with i-frames, stamina, hitstun,
# input buffer, guard with chip damage and guard break, flasks, boss stance break + riposte, delayed swings,
# tracking during wind-ups, strings with recovery windows, distance-gated move choice, heal punishing, phase 2.
#
# Everything is simulated by hand at 30 frames per second (no engine physics), so the game is deterministic
# given a seed and runs as fast as the CPU allows when headless. A Python agent connects over TCP
# (one JSON line per message): {"cmd":"reset","seed":1} or {"cmd":"step","a":k,"n":3} -> observation.
# User args (after --): port=11008 mode=train|movie|demo seed=0

const FPS := 30.0
const DT := 1.0 / 30.0
const ARENA_R := 13.5
var S := 2.0                        # boss scale (the Duelist is smaller: a human-sized fencer whose cuts reach the knight)
# player
const P_HP := 100.0
const P_ST := 100.0
var WALK := 3.0                     # player body: vars so embodiments (emb=...) can change them
var GUARD_WALK := 1.5
var ROLL_F := 24
var ROLL_I0 := 2
var ROLL_I1 := 14
var ROLL_DIST := 3.4
var EMB := "knight"
var MOVES_BASE := {}; var SN_BASE := []; var SM_BASE := []
var BUG := ""                       # planted bug for the blind test of the visual coach (analysis only)
var VAR := 0                        # boss variant seed (0 = none): minor moveset changes for the robustness test (H26)
var ATK_SPD := 1.0                  # attack animation speed multiplier
var DMG_P := 1.0                    # my damage / stance multiplier
var ST_COST := 1.0                  # stamina cost multiplier
var SWORD_SC := 1.0                 # weapon scale (reach)
var P_SC := 1.0                     # body scale (hurtbox, arm reach)
const EMBODIMENTS := {              # Aryan, Dec 1: "make sure it is versatile across embodiments"
    "knight": {},
    "duelist": {"SWORD_SC": 0.7, "ATK_SPD": 1.35, "DMG_P": 0.6, "ROLL_F": 21, "ROLL_I1": 16, "ROLL_DIST": 3.9, "WALK": 3.5, "ST_COST": 0.8},
    "greatsword": {"SWORD_SC": 1.75, "ATK_SPD": 0.72, "DMG_P": 1.8, "ROLL_F": 30, "ROLL_I0": 3, "ROLL_I1": 12, "ROLL_DIST": 2.8, "WALK": 2.6, "ST_COST": 1.4},
    "giant": {"P_SC": 1.3, "SWORD_SC": 1.25, "ATK_SPD": 0.9, "DMG_P": 1.2, "ROLL_I1": 12, "ROLL_DIST": 3.2, "WALK": 3.2},
}
const HITSTUN_F := 18
const BUF_F := 10
const FLASKS := 4
const P_DMG := {"light": 40.0, "heavy": 70.0}
const P_STANCE := {"light": 16.0, "heavy": 38.0}
# boss
var B_HP := 1200.0
const B_STANCE := 120.0
const BTN_NAMES := ["none", "roll", "light", "guard", "heal", "heavy"]

var MOVES := {
    "slice": {"anim": "2H_Melee_Attack_Slice", "speed": 0.75, "dmg": 24.0, "lunge": 1.2},
    "chop": {"anim": "2H_Melee_Attack_Chop", "speed": 0.7, "dmg": 32.0, "lunge": 0.8, "delay": 26, "ring": true},
    "spin": {"anim": "2H_Melee_Attack_Spin", "speed": 0.8, "dmg": 26.0, "lunge": 2.0},
    "stab": {"anim": "2H_Melee_Attack_Stab", "speed": 0.8, "dmg": 30.0, "lunge": 3.5, "delay": 14},
    "leap": {"anim": "1H_Melee_Attack_Jump_Chop", "speed": 0.55, "dmg": 38.0, "lunge": -1.0, "ring": true, "jump": true},
    # boss 4 "the Duelist": a one-handed fencer: fast diagonal cuts, a dual slash, a delayed thrust, a faster leap
    "d_diag": {"anim": "1H_Melee_Attack_Slice_Diagonal", "speed": 0.9, "dmg": 18.0, "lunge": 1.0, "a0min": 0.25},
    "d_stab": {"anim": "1H_Melee_Attack_Stab", "speed": 0.9, "dmg": 22.0, "lunge": 3.0, "delay": 12},
    "d_chop": {"anim": "1H_Melee_Attack_Chop", "speed": 0.8, "dmg": 26.0, "lunge": 1.0, "ring": true},
    "d_dual": {"anim": "Dualwield_Melee_Attack_Slice", "speed": 0.9, "dmg": 22.0, "lunge": 1.5},
    "d_leap": {"anim": "1H_Melee_Attack_Jump_Chop", "speed": 0.7, "dmg": 30.0, "lunge": -1.0, "ring": true, "jump": true},
    "stomp": {"anim": "Stomp_AoE", "speed": 0.9, "dmg": 26.0, "lunge": 0.0, "ring": true},
    "whirl": {"anim": "2H_Melee_Attack_Spinning", "speed": 0.9, "dmg": 20.0, "lunge": 2.5, "loops": 3},
}
var STRINGS_NEAR := [["slice", "slice", "chop"], ["slice", "spin"], ["chop"], ["stab", "slice"], ["spin"], ["slice", "chop"]]
var STRINGS_MID := [["stab"], ["stab", "spin"], ["leap"], ["stab", "slice", "chop"]]
var STRINGS_FAR := [["leap"], ["leap", "spin"]]
var ANIM_IDS := {}

var rng := RandomNumberGenerator.new()
var mode := "demo"
var BLEND := 0                       # boss animation cross-fade in frames (0 = clips pop, as in v1-v3)
var b_blend_src := []; var b_blend_t0 := -1000; var b_last_anim := ""
var DUEL := false                   # boss 4: the Duelist moveset (with v3's fair rules)
var FAIR := false                   # boss v3 = v2 with fair reads: only early (panic) rolls are read; leap hits on landing only
var TLIMIT := 240                  # fight time limit in seconds (tlimit=... to change; movies use a longer one)
var NOREAD := false                # boss 7: never reads rolls, but slice and chop swing twice (late rolls get caught)
var WHIRL_WIND := false            # boss 6: the whirl gets a 0.3 s wind-up per loop (on boss 5 its first loop lands on frame 1)
var BOSS8 := false
var STOMP := false
var REALHB := false                  # boss 10 = boss 9 + souls hitboxes: weapon capsule from the elbow to the tip, swept between frames; stomp centred on the boss
var b_prev_hb := []
var b_crowd := 0                    # frames the player has spent within 2 m of the boss (decays)
var DMG_X := 1.0                   # v2 boss 8: x1.35 damage, 1500 HP, delayed slice (calibrated: boss 6 is won 50% by a trained agent)
var HIT_R := 0.45                   # axe-to-body distance that counts as a hit (boss 5: 0.6, see docs H2)
var HARD := false                   # boss v2: faster tracking, roll reading, shockwaves, whirlwind, shorter recoveries
var rings := []                     # [center, radius, hit_done]
var ring_mesh: MeshInstance3D
var b_read := false
var b_loop := 0
var port := 11008
var server: TCPServer
var peer: StreamPeerTCP
var frames_left := 0
var cur_action := 0
var hud: Dictionary = {}

# actors
var player: Node3D
var p_ap: AnimationPlayer
var p_skel: Skeleton3D
var p_sword: MeshInstance3D
var boss: Node3D
var b_ap: AnimationPlayer
var b_skel: Skeleton3D
var b_axe: MeshInstance3D
var b_attach: BoneAttachment3D
var cam: Camera3D
var active := {}                    # anim name -> [t0, t1] seconds where the weapon moves fast

# state
var t := 0
var p_pos := Vector3.ZERO
var p_yaw := 0.0
var p_state := "idle"
var p_t := 0
var p_dir := Vector3.ZERO
var p_hp := P_HP
var p_st := P_ST
var p_flasks := FLASKS
var p_buf := []                     # [dir, btn, frame]
var p_hit_done := false
var p_anim := "Idle"
var p_anim_t := 0.0
var b_pos := Vector3.ZERO
var b_yaw := 0.0
var b_state := "idle"
var b_t := 0
var b_move := ""
var b_queue := []
var b_hp := 1200.0
var b_stance := B_STANCE
var b_stance_t := -999
var b_stun := 0
var b_anim := "Idle"
var b_anim_t := 0.0
var b_hit_done := false
var b_hold := 0
var b_hold_at := -1.0
var b_lunge_dir := Vector3.ZERO
var b_lunge := 0.0
var b_recover := 0
var VAR_FP := 0          # fingerprint of the moveset actually in force (hash of MOVES + strings), reported in every obs
var VAR_ERR := ""
var VAR_SPD := 1.0        # diagnostic: mean speed ratio of the moves vs the base boss, and the fastest
var VAR_SPDMAX := 1.0
var DUMMY := false        # H40: variant 9999 = practice dummy, the boss never attacks (learning one's own controls)
var b_strafe := 1.0
var b_serial := 0
var phase := 1
var events := {}
var done := false
var outcome := ""

func _ready():
    for a in OS.get_cmdline_user_args():
        var kv = a.split("=")
        if kv.size() == 2:
            if kv[0] == "port": port = int(kv[1])
            elif kv[0] == "mode": mode = kv[1]
            elif kv[0] == "seed": rng.seed = int(kv[1])
            elif kv[0] == "boss": HARD = kv[1] in ["2", "3", "5", "6", "7"]; FAIR = kv[1] in ["3", "4", "5", "6", "7"]; DUEL = kv[1] == "4"; HARD = HARD or DUEL; HIT_R = 0.6 if kv[1] in ["5", "6", "7"] else 0.45; WHIRL_WIND = kv[1] in ["6", "7"]; NOREAD = kv[1] == "7"
            elif kv[0] == "blend": BLEND = int(kv[1])
            elif kv[0] == "emb": EMB = kv[1]
            elif kv[0] == "bug": BUG = kv[1]
            elif kv[0] == "var": VAR = int(kv[1])
            if kv[0] == "boss" and kv[1] in ["9", "10"]: STOMP = true
            if kv[0] == "boss" and kv[1] == "10": REALHB = true
            if kv[0] == "boss" and kv[1] in ["8", "9", "10"]:
                BOSS8 = true; HARD = true; FAIR = true; HIT_R = 0.6; WHIRL_WIND = true
            elif kv[0] == "tlimit": TLIMIT = int(kv[1])
            elif kv[0] == "out": h_path = kv[1]
            elif kv[0] == "file": rp_path = kv[1]
            elif kv[0] == "fights": h_max = int(kv[1])
    if BOSS8:
        DMG_X = 1.35; B_HP = 1500.0; MOVES["slice"]["delay"] = 12
    if REALHB: DMG_X = 1.0          # boss 10: swings now connect at every range, so the x1.35 that compensated for misses goes
    if DUEL: S = 1.3
    for k in EMBODIMENTS.get(EMB, {}): set(k, EMBODIMENTS[EMB][k])
    if REALHB:      # the uppercut clip swung past a standing player at every range (probe: 0/72 hits); use a wide horizontal sweep
        ALIAS_B["2H_Melee_Attack_Spin"] = "SlashH_R2L"; MOVES["spin"]["speed"] = 0.55
        MOVES["stomp"]["speed"] = 0.5     # stomp telegraph was 0.19-0.26 s (unreactable; souls stomps show a ~0.5 s crouch)
    if WHIRL_WIND: MOVES["whirl"]["a0min"] = 0.3
    if NOREAD:
        MOVES["slice"]["loops"] = 2; MOVES["chop"]["loops"] = 2
    build_world()
    if HARD:
        STRINGS_NEAR = [["slice", "slice", "chop"], ["slice", "whirl"], ["chop"], ["stab", "slice"], ["spin"], ["slice", "chop", "leap"], ["whirl", "chop"]]
        STRINGS_MID = [["stab"], ["stab", "spin"], ["leap"], ["stab", "slice", "chop"], ["whirl"]]
    if DUEL:
        STRINGS_NEAR = [["d_diag", "d_diag", "d_chop"], ["d_dual", "d_diag"], ["d_stab", "d_dual"], ["d_diag", "d_dual", "d_chop"], ["d_chop"]]
        STRINGS_MID = [["d_stab"], ["d_stab", "d_diag"], ["d_leap"], ["d_leap", "d_dual"]]
        STRINGS_FAR = [["d_leap"]]
    var i := 0
    for k in ["Idle", "2H_Melee_Idle", "Walking_D_Skeletons", "Running_A", "Running_Strafe_Left", "Running_Strafe_Right", "Hit_B"]:
        ANIM_IDS[k] = i; i += 1
    for k in MOVES: ANIM_IDS[MOVES[k]["anim"]] = i; i += 1
    measure_active_windows()
    reset_fight(rng.seed)
    if mode == "replay": replay_start(); return
    if mode == "train" or mode == "movie":
        server = TCPServer.new()
        server.listen(port, "127.0.0.1")
        print("LISTEN ", port)
    if mode == "train":
        Engine.max_fps = 0
    if mode == "human": human_start()
    MOVES_BASE = MOVES.duplicate(true); SN_BASE = STRINGS_NEAR.duplicate(true); SM_BASE = STRINGS_MID.duplicate(true)
    if VAR > 0: apply_variant(VAR)
    else: VAR_FP = (str(MOVES) + str(STRINGS_NEAR) + str(STRINGS_MID)).hash()

func apply_variant(v: int):
    VAR_ERR = ""
    if v >= 9000 and v < 10000 and not v in [9001, 9002, 9003, 9004, 9005, 9999]:
        VAR_ERR = "unknown variant %d" % v      # no silent fallback to the base boss
    _apply_variant(v)
    VAR_FP = (str(MOVES) + str(STRINGS_NEAR) + str(STRINGS_MID)).hash()
    var tot := 0.0; VAR_SPDMAX = 0.0
    for m in MOVES:
        var r := float(MOVES[m]["speed"]) / float(MOVES_BASE[m]["speed"]); tot += r; VAR_SPDMAX = maxf(VAR_SPDMAX, r)
    VAR_SPD = tot / MOVES.size()

func _apply_variant(v: int):
    # minor moveset changes (H26/H28): each move's speed, lunge, damage and delay perturbed, strings reversed/extended.
    # v = 0 restores the base boss. The measured active windows are in clip time, so they stay valid.
    MOVES = MOVES_BASE.duplicate(true); STRINGS_NEAR = SN_BASE.duplicate(true); STRINGS_MID = SM_BASE.duplicate(true)
    DUMMY = v == 9999
    if v <= 0: return
    if v >= 9000 and v < 10000:   # (fixed Dec 3: was `v >= 9000`, which sent every variant >= 9000 back to the base boss) beyond the training range (review): 9001 all swings x1.4 faster, 9002 x0.7 slower, 9003 strings shuffled
        if v == 9001 or v == 9002 or v == 9004 or v == 9005:     # 9004 x1.7 and 9005 x0.5: beyond even the wide range
            var sm := {9001: 1.4, 9002: 0.7, 9004: 1.7, 9005: 0.5}
            for m in MOVES: MOVES[m]["speed"] = float(MOVES[m]["speed"]) * float(sm[v])
        if v == 9003:
            var vs := RandomNumberGenerator.new(); vs.seed = 9003
            var allm := ["slice", "chop", "spin", "stab", "leap", "whirl"]
            for pool in [STRINGS_NEAR, STRINGS_MID]:
                for st in pool:
                    for i in st.size(): st[i] = allm[vs.randi() % allm.size()]
        return
    var vr := RandomNumberGenerator.new(); vr.seed = v
    var wide := v >= 200000      # H31d: wide variants, speed x0.6-1.5 per move (gen6 failed on x1.4 swings)
    var mask := OS.get_environment("ARENA_VARMASK")    # diagnosis: apply only some kinds of change (s speed, l lunge, d damage, h delays, t strings)
    if mask == "": mask = "sldht"
    for m in MOVES:      # the random draws happen regardless of the mask, so a variant's other changes stay the same
        var sp := vr.randf_range(0.6, 1.5) if wide else vr.randf_range(0.8, 1.25)
        var lu := vr.randf_range(0.7, 1.4) if float(MOVES[m]["lunge"]) > 0 else 1.0
        var dg := vr.randf_range(0.8, 1.2)
        if "s" in mask: MOVES[m]["speed"] = float(MOVES[m]["speed"]) * sp
        if "l" in mask: MOVES[m]["lunge"] = float(MOVES[m]["lunge"]) * lu
        if "d" in mask: MOVES[m]["dmg"] = float(MOVES[m]["dmg"]) * dg
        if MOVES[m].has("delay"):
            var f := vr.randf_range(0.5, 1.6)
            if "h" in mask: MOVES[m]["delay"] = int(MOVES[m]["delay"] * f)
        elif vr.randf() < 0.25:
            var nd := vr.randi_range(8, 20)
            if "h" in mask: MOVES[m]["delay"] = nd
    for pool in [STRINGS_NEAR, STRINGS_MID]:
        for st in pool:
            var rv: bool = st.size() > 1 and vr.randf() < 0.5
            if rv and "t" in mask: st.reverse()
            if vr.randf() < 0.2:
                var ex = pool[vr.randi() % pool.size()][0]
                if "t" in mask: st.append(ex)
    if v >= 400000:   # H38b rhythm variants: each move has its own fixed hold before the strike, the same every time,
        for m in MOVES:   # like a real boss's delayed attack. Unknown in fight 1; remembered after.
            MOVES[m]["fixhold"] = vr.randi_range(0, 3) * 8      # 0 / 8 / 16 / 24 frames = 0 to 0.8 s at 30 Hz

# ---------------------------------------------------------------- world
func mat(c: Color, rough := 0.9) -> StandardMaterial3D:
    var m := StandardMaterial3D.new(); m.albedo_color = c; m.roughness = rough; return m

func build_world():
    var env := WorldEnvironment.new(); var e := Environment.new()
    e.background_mode = Environment.BG_COLOR; e.background_color = Color(0.32, 0.30, 0.34)
    e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR; e.ambient_light_color = Color(0.55, 0.52, 0.6); e.ambient_light_energy = 0.6
    e.fog_enabled = true; e.fog_light_color = Color(0.45, 0.42, 0.48); e.fog_density = 0.02
    e.tonemap_mode = Environment.TONE_MAPPER_FILMIC
    env.environment = e; add_child(env)
    var sun := DirectionalLight3D.new(); sun.rotation_degrees = Vector3(-55, 35, 0); sun.light_energy = 1.1
    sun.light_color = Color(1.0, 0.92, 0.8); sun.shadow_enabled = true; add_child(sun)
    # stone floor with a noise texture
    var floor_mi := MeshInstance3D.new(); var pm := PlaneMesh.new(); pm.size = Vector2(40, 40); floor_mi.mesh = pm
    var fm := mat(Color(0.42, 0.40, 0.38)); var nt := NoiseTexture2D.new(); nt.noise = FastNoiseLite.new(); nt.width = 512; nt.height = 512
    nt.seamless = true; (nt.noise as FastNoiseLite).frequency = 0.05; fm.albedo_texture = nt; fm.uv1_scale = Vector3(10, 10, 10)
    var cob: StandardMaterial3D = load("res://assets/castle/TinyCobble01.tres").duplicate(); cob.uv1_scale = Vector3(14, 14, 14); cob.albedo_color = Color(0.36, 0.34, 0.33)
    floor_mi.material_override = cob; add_child(floor_mi)
    # circular courtyard wall with pillars, and a fog gate
    var wall_m: StandardMaterial3D = load("res://assets/castle/TinyBrick02.tres").duplicate(); wall_m.uv1_triplanar = true; wall_m.uv1_scale = Vector3(0.6, 0.6, 0.6); wall_m.albedo_color = Color(0.5, 0.46, 0.42)
    var n := 36
    for k in range(n):
        var ang := TAU * k / n
        var seg := MeshInstance3D.new(); var bm := BoxMesh.new()
        var h := 7.0 if k % 6 != 0 else 9.0
        bm.size = Vector3(2.5, h, 1.2) if k % 6 != 0 else Vector3(1.6, h, 1.6)
        seg.mesh = bm; seg.material_override = wall_m
        if k == 9:
            var fogm := StandardMaterial3D.new(); fogm.albedo_color = Color(1, 0.95, 0.8, 0.35)
            fogm.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA; fogm.emission_enabled = true; fogm.emission = Color(0.9, 0.8, 0.5); fogm.emission_energy_multiplier = 0.6
            seg.material_override = fogm; bm.size = Vector3(2.5, 4.5, 0.2); h = 4.5
        seg.position = Vector3(cos(ang) * (ARENA_R + 1.5), h / 2.0, sin(ang) * (ARENA_R + 1.5))
        seg.rotation.y = -ang + PI / 2
        add_child(seg)
        if k % 6 == 3:
            var torch := OmniLight3D.new(); torch.light_color = Color(1.0, 0.6, 0.25); torch.light_energy = 2.5; torch.omni_range = 9.0
            torch.position = Vector3(cos(ang) * ARENA_R, 3.2, sin(ang) * ARENA_R); add_child(torch)
    # actors (arena v2): realistic humanoids (CC0 "mannyquin" rig + souls animation set from Cat's Godot 4 souls-like
    # template, Unlicense/CC0). The KayKit clip names the fight logic uses are aliased onto the souls clips (ALIAS_*).
    var mlib: AnimationLibrary = load("res://assets/MeleeLib.res")
    player = load("res://assets/characters/mannyquin.glb").instantiate(); add_child(player)
    player.scale = Vector3.ONE * P_SC
    p_ap = player.find_child("AnimationPlayer", true, false)
    p_skel = player.find_child("GeneralSkeleton", true, false)
    alias_anims(p_ap, mlib, ALIAS_P)
    p_sword = attach_weapon(p_skel, "RightHand", "Sword", Transform3D(Basis(Vector3(-4.37e-08, 0, -1), Vector3(1, -4.37e-08, -4.37e-08), Vector3(-4.37e-08, -1, 0)), Vector3(0, 0.085, 0.025)), SWORD_SC)
    attach_weapon(p_skel, "LeftHand", "Shield", Transform3D(Basis(Vector3(-4.37e-08, 1, 0), Vector3(-1, -4.37e-08, 0), Vector3(0, 0, 1)), Vector3(0, 0.095, 0.02)), 1.0)
    boss = load("res://assets/characters/mannyquin.glb").instantiate(); boss.scale = Vector3(S, S, S); add_child(boss)
    b_ap = boss.find_child("AnimationPlayer", true, false)
    b_skel = boss.find_child("GeneralSkeleton", true, false)
    alias_anims(b_ap, mlib, ALIAS_B)
    dress(player, "res://assets/scalemail.tres", "res://assets/metal_blue.tres", false)
    var steel := StandardMaterial3D.new(); steel.albedo_color = Color(0.78, 0.76, 0.72); steel.metallic = 0.8; steel.roughness = 0.35
    for mi in player.find_children("Armor", "MeshInstance3D", true, false):
        for k in mi.mesh.get_surface_count(): mi.set_surface_override_material(k, steel)   # silver knight vs black boss
    dress(boss, "res://assets/metal_black.tres", "res://assets/metal_black.tres", true)
    b_axe = attach_weapon(b_skel, "RightHand", "Ax", Transform3D(Basis(Vector3(-4.37e-08, 0, -1), Vector3(1, -4.37e-08, -4.37e-08), Vector3(-4.37e-08, -1, 0)), Vector3(0, 0.085, 0.025)), 1.6)
    for ap in [p_ap, b_ap]:
        ap.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
    cam = Camera3D.new(); cam.fov = 60; add_child(cam)
    ring_mesh = MeshInstance3D.new(); var tm := TorusMesh.new(); tm.inner_radius = 0.92; tm.outer_radius = 1.0; ring_mesh.mesh = tm
    var rmat := StandardMaterial3D.new(); rmat.albedo_color = Color(1.0, 0.85, 0.5, 0.7); rmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
    rmat.emission_enabled = true; rmat.emission = Color(1.0, 0.7, 0.3); ring_mesh.material_override = rmat; ring_mesh.visible = false; add_child(ring_mesh)
    if mode != "train": build_hud()


# ---------------------------------------------------------------- arena v2 skin
var ALIAS_P := {"Idle": "LightIdle", "Running_A": "LightWalking", "Running_Strafe_Left": "LightStrafeLwalk",
    "Running_Strafe_Right": "LightStrafeRwalk", "Walking_Backwards": "LightWalking", "Dodge_Forward": "Roll",
    "Dodge_Backward": "Roll", "Dodge_Left": "Roll45L", "Dodge_Right": "Roll45R", "1H_Melee_Attack_Slice_Horizontal": "Slash1",
    "1H_Melee_Attack_Chop": "Slash3", "Blocking": "Guarding", "Use_Item": "ItemUseFail", "Hit_A": "Hurt1", "Hit_B": "Hurt2",
    "Death_A": "Die1"}
var ALIAS_B := {"Idle": "HeavyIdle", "2H_Melee_Idle": "HeavyIdle", "Walking_D_Skeletons": "HeavyWalking", "Running_A": "HeavyRunning",
    "Running_Strafe_Left": "HeavyStrafeLWalk", "Running_Strafe_Right": "HeavyStrafeRWalk", "Hit_A": "Hurt1", "Hit_B": "Hurt2", "Death_A": "Die1",
    "2H_Melee_Attack_Slice": "Heavy2", "2H_Melee_Attack_Chop": "Heavy1", "2H_Melee_Attack_Spin": "HeavyUppercut",
    "2H_Melee_Attack_Stab": "Stab1", "1H_Melee_Attack_Jump_Chop": "HeavyRelease", "2H_Melee_Attack_Spinning": "HeavySpin",
    "1H_Melee_Attack_Slice_Diagonal": "SlashH_L2R", "1H_Melee_Attack_Stab": "Stab1", "1H_Melee_Attack_Chop": "Slash3",
    "Dualwield_Melee_Attack_Slice": "SlashH_R2L", "Stomp_AoE": "HeavyJumpAttack"}

func dress(actor: Node, armor: String, helm: String, helmed: bool):
    var M := {"Armor": load(armor), "Helm": load(helm), "Eyes": load("res://assets/characters/eyes.tres"),
        "Hair": load("res://assets/characters/hair_material.tres"), "Lashes": load("res://assets/characters/lashes.tres")}
    for mi in actor.find_children("*", "MeshInstance3D", true, false):
        if mi.mesh == null: continue
        if mi.name == "Helm": mi.visible = helmed
        if mi.name == "Hair": mi.visible = not helmed
        for k in mi.mesh.get_surface_count():
            var m = M.get(mi.name)
            if mi.name == "MannyQuinn": m = load("res://assets/characters/skin_m.tres") if k == 0 else load("res://assets/characters/cloth.tres")
            if m != null: mi.set_surface_override_material(k, m)

func alias_anims(ap: AnimationPlayer, src: AnimationLibrary, alias: Dictionary):
    var lib := AnimationLibrary.new()
    for k in alias: lib.add_animation(k, src.get_animation(alias[k]))
    for n in ap.get_animation_library_list(): ap.remove_animation_library(n)
    ap.add_animation_library("", lib)

func attach_weapon(skel: Skeleton3D, bone: String, mesh_name: String, pivot: Transform3D, sc: float) -> MeshInstance3D:
    var ba := BoneAttachment3D.new(); ba.bone_name = bone; skel.add_child(ba)
    var pv := Node3D.new(); pv.transform = pivot; ba.add_child(pv)
    var w = load("res://assets/templateweapons.glb").instantiate()
    var m: MeshInstance3D = w.find_child(mesh_name, true, false)
    w.remove_child(m); m.owner = null; m.transform = Transform3D.IDENTITY; m.scale = Vector3(sc, sc, sc); pv.add_child(m); w.free()
    return m

func find_mesh(n: Node) -> MeshInstance3D:
    if n is MeshInstance3D: return n
    for c in n.get_children():
        var m := find_mesh(c)
        if m != null: return m
    return null

func build_hud():
    var cl := CanvasLayer.new(); add_child(cl)
    var mk = func(pos: Vector2, size: Vector2, col: Color) -> ProgressBar:
        var pb := ProgressBar.new(); pb.position = pos; pb.size = size; pb.show_percentage = false
        var sb := StyleBoxFlat.new(); sb.bg_color = col; pb.add_theme_stylebox_override("fill", sb)
        var bg := StyleBoxFlat.new(); bg.bg_color = Color(0.08, 0.08, 0.08, 0.8); pb.add_theme_stylebox_override("background", bg)
        cl.add_child(pb); return pb
    hud["hp"] = mk.call(Vector2(30, 30), Vector2(300, 12), Color(0.7, 0.1, 0.1))
    hud["st"] = mk.call(Vector2(30, 48), Vector2(220, 8), Color(0.2, 0.6, 0.25))
    hud["bhp"] = mk.call(Vector2(180, 480), Vector2(600, 12), Color(0.6, 0.08, 0.08))
    var lb := Label.new(); lb.text = "Hollow Warden" if not HARD else "Hollow Warden, the Unbowed"; lb.position = Vector2(180, 455); cl.add_child(lb)
    var info := Label.new(); info.position = Vector2(30, 62); cl.add_child(info); hud["info"] = info

func update_hud():
    if hud.is_empty(): return
    hud["hp"].value = 100.0 * p_hp / P_HP; hud["st"].value = 100.0 * p_st / P_ST; hud["bhp"].value = 100.0 * b_hp / B_HP
    hud["info"].text = "flasks %d   %s" % [p_flasks, "STANCE BROKEN" if b_stun > 0 else ""]

# ---------------------------------------------------------------- animation helpers
func pose(ap: AnimationPlayer, anim: String, time: float):
    if ap.current_animation != anim:
        ap.play(anim, 0.0, 1.0)
    ap.seek(time, true)

func pose_boss():
    # cross-fade from the pose held when the clip changed, so a new move's first frames look like the last move's end
    if BLEND > 0 and b_anim != b_last_anim and b_last_anim != "":
        b_blend_src = []
        for i in b_skel.get_bone_count():
            b_blend_src.append([b_skel.get_bone_pose_position(i), b_skel.get_bone_pose_rotation(i)])
        b_blend_t0 = t
    b_last_anim = b_anim
    pose(b_ap, b_anim, b_anim_t)
    if BLEND > 0 and t - b_blend_t0 < BLEND and b_blend_src.size() == b_skel.get_bone_count():
        var w := 1.0 - float(t - b_blend_t0 + 1) / float(BLEND + 1)
        for i in b_skel.get_bone_count():
            b_skel.set_bone_pose_position(i, b_skel.get_bone_pose_position(i).lerp(b_blend_src[i][0], w))
            b_skel.set_bone_pose_rotation(i, b_skel.get_bone_pose_rotation(i).slerp(b_blend_src[i][1], w))

func anim_len(ap: AnimationPlayer, anim: String) -> float:
    return ap.get_animation(anim).length

func blade(mi: MeshInstance3D, skel: Skeleton3D, bone: String) -> Array:
    # world-space segment along the longest axis of the weapon mesh, following the hand bone
    var bi := skel.find_bone(bone)
    var tr := skel.global_transform * skel.get_bone_global_pose(bi)
    var local := Transform3D.IDENTITY
    var nd: Node = mi
    while nd != null and not (nd is BoneAttachment3D) and nd != skel:
        if nd is Node3D: local = (nd as Node3D).transform * local
        nd = nd.get_parent()
    var ab := mi.get_aabb()
    var ax := 0
    if ab.size.y > ab.size[ax]: ax = 1
    if ab.size.z > ab.size[ax]: ax = 2
    var c := ab.get_center(); var h := Vector3.ZERO; h[ax] = ab.size[ax] * 0.5
    var w := tr * local
    return [w * (c - h * 0.6), w * (c + h)]

func seg_dist(p1: Vector3, q1: Vector3, p2: Vector3, q2: Vector3) -> float:
    var d1 := q1 - p1; var d2 := q2 - p2; var r := p1 - p2
    var a := d1.dot(d1); var e := d2.dot(d2); var f := d2.dot(r)
    var s := 0.0; var u := 0.0
    if a <= 1e-8 and e <= 1e-8: return r.length()
    if a <= 1e-8:
        u = clamp(f / e, 0.0, 1.0)
    else:
        var c := d1.dot(r)
        if e <= 1e-8:
            s = clamp(-c / a, 0.0, 1.0)
        else:
            var b := d1.dot(d2); var den := a * e - b * b
            s = clamp((b * f - c * e) / den, 0.0, 1.0) if den != 0.0 else 0.0
            u = (b * s + f) / e
            if u < 0.0:
                u = 0.0; s = clamp(-c / a, 0.0, 1.0)
            elif u > 1.0:
                u = 1.0; s = clamp((b - c) / a, 0.0, 1.0)
    return ((p1 + d1 * s) - (p2 + d2 * u)).length()

func measure_active_windows():
    # active frames = where the weapon tip moves fast (the swing), measured from the animation itself
    boss.position = Vector3.ZERO; boss.rotation = Vector3.ZERO
    var anims := []
    for k in MOVES: anims.append(MOVES[k]["anim"])
    for anim in anims:
        var L := anim_len(b_ap, anim); var nsm := 48; var sp := []; var prev = null
        for k in range(nsm + 1):
            pose(b_ap, anim, L * k / nsm)
            var tip: Vector3 = blade(b_axe, b_skel, "RightHand")[1]
            sp.append(0.0 if prev == null else (tip - prev).length()); prev = tip
        var mx := 0.0
        for v in sp: mx = max(mx, v)
        var lo := -1; var hi := -1
        for k in range(sp.size()):
            if sp[k] > 0.45 * mx:
                if lo < 0: lo = k
                hi = k
        active[anim] = [L * max(lo - 1, 0) / nsm, L * hi / nsm]
    for anim in ["1H_Melee_Attack_Slice_Horizontal", "1H_Melee_Attack_Chop"]:
        var L := anim_len(p_ap, anim); var nsm := 40; var sp := []; var prev = null
        player.position = Vector3.ZERO; player.rotation = Vector3.ZERO
        for k in range(nsm + 1):
            pose(p_ap, anim, L * k / nsm)
            var tip: Vector3 = blade(p_sword, p_skel, "RightHand")[1]
            sp.append(0.0 if prev == null else (tip - prev).length()); prev = tip
        var mx := 0.0
        for v in sp: mx = max(mx, v)
        var lo := -1; var hi := -1
        for k in range(sp.size()):
            if sp[k] > 0.45 * mx:
                if lo < 0: lo = k
                hi = k
        active[anim] = [L * max(lo - 1, 0) / nsm, L * hi / nsm]
    print("ACTIVE ", active)

# ---------------------------------------------------------------- fight
func reset_fight(seed: int):
    rng.seed = seed
    t = 0; done = false; outcome = ""
    var a0 := rng.randf() * TAU
    p_pos = Vector3(cos(a0), 0, sin(a0)) * 7.0; b_pos = -p_pos * 0.6
    p_yaw = yaw_to(p_pos, b_pos); b_yaw = yaw_to(b_pos, p_pos)
    p_state = "idle"; p_t = 0; p_hp = P_HP; p_st = P_ST; p_flasks = FLASKS; p_buf = []
    b_state = "idle"; b_t = 0; b_queue = []; b_hp = B_HP; b_stance = B_STANCE; b_stun = 0; b_recover = 20; phase = 1
    b_move = ""; b_serial = 0; rings = []
    events = {}
    render_actors()

func yaw_to(a: Vector3, b: Vector3) -> float:
    var d := b - a
    return atan2(d.x, d.z)          # models face +Z

func fwd(y: float) -> Vector3:
    return Vector3(sin(y), 0, cos(y))

func turn(y: float, target: float, max_step: float) -> float:
    var d := wrapf(target - y, -PI, PI)
    return y + clamp(d, -max_step, max_step)

func p_free() -> bool:
    if p_state in ["idle", "move", "guard"]: return true
    if p_state == "roll": return p_t >= ROLL_F
    if p_state == "light": return p_t >= int(25 / ATK_SPD)
    if p_state == "heavy": return p_t >= int(36 / ATK_SPD)
    if p_state == "heal": return p_t >= 40
    if p_state == "hitstun": return p_t >= HITSTUN_F
    if p_state == "guardbreak": return p_t >= 40
    return false

func p_iframes() -> bool:
    if BUG == "noiframe" and b_serial % 2 == 0: return false
    return p_state == "roll" and p_t >= ROLL_I0 and p_t <= ROLL_I1

func dir_vec(d: int) -> Vector3:
    if d == 0: return Vector3.ZERO
    var base := yaw_to(p_pos, b_pos)       # 1 = toward the boss, then counter-clockwise in 45 degree steps
    return fwd(base + (d - 1) * PI / 4.0)

func player_input(a: int):
    var d := a / 6; var btn := a % 6
    if btn in [1, 2, 4, 5] and not p_free():
        p_buf = [d, btn, t]
    elif p_free() and btn in [0, 3] and p_buf.size() > 0 and t - p_buf[2] <= BUF_F:
        d = p_buf[0]; btn = p_buf[1]; p_buf = []
    if not p_free(): return
    if btn == 1 and p_st > 0:
        p_state = "roll"; p_t = 0; p_st -= 18.0 * ST_COST
        p_dir = dir_vec(d if d != 0 else 5)
    elif btn == 2 and p_st > 0:
        p_state = "light"; p_t = 0; p_st -= 12.0 * ST_COST; p_hit_done = false
    elif btn == 5 and p_st > 0:
        p_state = "heavy"; p_t = 0; p_st -= 22.0 * ST_COST; p_hit_done = false
    elif btn == 4 and p_flasks > 0:
        p_state = "heal"; p_t = 0; p_flasks -= 1
    else:
        var ns := "guard" if btn == 3 else ("move" if d != 0 else "idle")
        if ns != p_state: p_t = 0
        p_state = ns; p_dir = dir_vec(d)

func step_player():
    p_t += 1
    var face := yaw_to(p_pos, b_pos)
    match p_state:
        "idle":
            p_anim = "Idle"; p_anim_t = p_t * DT
            p_st = min(P_ST, p_st + 45.0 * DT)
        "move":
            p_pos += p_dir * WALK * DT
            var rel := wrapf(atan2(p_dir.x, p_dir.z) - face, -PI, PI)
            if abs(rel) < PI / 4: p_anim = "Running_A"
            elif abs(rel) > 3 * PI / 4: p_anim = "Walking_Backwards"
            else: p_anim = "Running_Strafe_Left" if rel > 0 else "Running_Strafe_Right"
            p_anim_t = p_t * DT; p_st = min(P_ST, p_st + 45.0 * DT)
        "guard":
            p_pos += p_dir * GUARD_WALK * DT
            p_anim = "Blocking"; p_anim_t = p_t * DT; p_st = min(P_ST, p_st + 15.0 * DT)
        "roll":
            var rf := int(16 * ROLL_F / 24.0)
            if p_t <= rf: p_pos += p_dir * (ROLL_DIST / float(rf))
            var rel := wrapf(atan2(p_dir.x, p_dir.z) - face, -PI, PI)
            if abs(rel) < PI / 4: p_anim = "Dodge_Forward"
            elif abs(rel) > 3 * PI / 4: p_anim = "Dodge_Backward"
            else: p_anim = "Dodge_Left" if rel > 0 else "Dodge_Right"
            p_anim_t = min(0.4, p_t * DT * 0.6)
        "light", "heavy":
            var anim := "1H_Melee_Attack_Slice_Horizontal" if p_state == "light" else "1H_Melee_Attack_Chop"
            var spd := (1.3 if p_state == "light" else 0.9) * ATK_SPD
            p_anim = anim; p_anim_t = min(anim_len(p_ap, anim), p_t * DT * spd)
        "heal":
            p_anim = "Use_Item"; p_anim_t = min(anim_len(p_ap, "Use_Item"), p_t * DT * 0.9)
            if p_t == 22 and BUG != "heal": p_hp = min(P_HP, p_hp + 45.0)
        "hitstun", "guardbreak":
            p_anim = "Hit_A"; p_anim_t = min(anim_len(p_ap, "Hit_A"), p_t * DT * (1.0 if p_state == "hitstun" else 0.5))
        "dead":
            p_anim = "Death_A"; p_anim_t = min(anim_len(p_ap, "Death_A"), p_t * DT)
    if p_state in ["idle", "move", "guard", "light", "heavy", "heal"]:
        p_yaw = turn(p_yaw, face, deg_to_rad(540) * DT)
    elif p_state == "roll":
        p_yaw = turn(p_yaw, atan2(p_dir.x, p_dir.z) if p_t < 3 else face, deg_to_rad(720) * DT)
    if p_pos.length() > ARENA_R: p_pos = p_pos.normalized() * ARENA_R

func boss_choose():
    var d := (p_pos - b_pos).length()
    if DUMMY:
        b_recover = 30; b_state = "idle"; b_t = 0; return
    if b_queue.size() > 0:
        start_move(b_queue.pop_front()); return
    if b_recover > 0:
        b_state = "idle"; b_t = 0; return
    if STOMP and b_crowd > 30 and rng.randf() < 0.7:     # v2 boss 8: punishes standing under it (v2 boss 9 = boss 8 + this stomp)
        b_crowd = 0; b_queue = ["stomp"]; start_move(b_queue.pop_front()); return
    var healing := p_state == "heal"
    if healing and d < 10.0:
        b_queue = (["d_stab"] if d < 6.0 else ["d_leap"]) if DUEL else (["stab"] if d < 6.0 else ["leap"])
        start_move(b_queue.pop_front()); return
    var pool: Array
    if d < 4.8: pool = STRINGS_NEAR
    elif d < 9.0: pool = STRINGS_MID
    else: pool = STRINGS_FAR
    var aggr := (0.8 if phase == 1 else 0.9) + (0.08 if HARD else 0.0)
    if d > 4.8 and rng.randf() < (0.75 if d < 9.0 else 0.6):
        b_state = "walk"; b_t = 0; return             # close the distance first, mostly
    if rng.randf() > aggr:
        b_state = "strafe"; b_t = 0; b_strafe = 1.0 if rng.randf() < 0.5 else -1.0; return
    var s: Array = pool[rng.randi() % pool.size()].duplicate()
    if phase == 2 and rng.randf() < 0.4: s.append("d_dual" if DUEL else "spin")
    b_queue = s
    start_move(b_queue.pop_front())

func start_move(m: String):
    if BLEND > 0: b_anim = MOVES[m]["anim"]       # switch the clip with the clock (no one-frame restart of the idle clip)
    b_state = "attack"; b_move = m; b_t = 0; b_anim_t = 0.0; b_hit_done = false; b_serial += 1; b_read = false; b_loop = 0; b_prev_hb = []
    var mv: Dictionary = MOVES[m]
    b_hold = 0; b_hold_at = -1.0
    if mv.has("fixhold"):
        b_hold = int(mv["fixhold"]); b_hold_at = max(0.0, active[mv["anim"]][0] - 0.12) if b_hold > 0 else -1.0
    elif mv.has("delay") and rng.randf() < 0.65:
        b_hold = rng.randi_range(6, int(mv["delay"])); b_hold_at = max(0.0, active[mv["anim"]][0] - 0.12)
    var d := (p_pos - b_pos).length()
    if float(mv["lunge"]) < 0: b_lunge = clamp(d - 1.8, 0.0, 12.0)        # leap: land on the player
    else: b_lunge = clamp(min(float(mv["lunge"]), d - (1.4 if DUEL else 1.6)), 0.0, 6.0)

func step_boss():
    b_crowd = b_crowd + 1 if (p_pos - b_pos).length() < 2.0 else max(0, b_crowd - 2)
    b_t += 1
    if b_stun > 0:
        b_stun -= 1; b_anim = "Hit_B"; b_anim_t = min(anim_len(b_ap, "Hit_B") * 0.6, b_t * DT * 0.25)
        if b_stun == 0: b_stance = B_STANCE; b_state = "idle"; b_t = 0; b_recover = 10
        return
    if t - b_stance_t > 90: b_stance = min(B_STANCE, b_stance + 10.0 * DT)
    var spdm := 1.15 if phase == 2 else 1.0
    var face := yaw_to(b_pos, p_pos); var d := (p_pos - b_pos).length()
    match b_state:
        "idle":
            b_anim = "2H_Melee_Idle"; b_anim_t = b_t * DT
            b_yaw = turn(b_yaw, face, deg_to_rad(120) * DT)
            b_recover -= 1
            if b_recover <= 0: boss_choose()
        "walk":
            b_anim = "Walking_D_Skeletons"; b_anim_t = b_t * DT
            b_yaw = turn(b_yaw, face, deg_to_rad(150) * DT)
            var run := d > 8.0
            b_anim = "Running_A" if run else "Walking_D_Skeletons"; b_anim_t = b_t * DT * (0.7 if run else 1.0)
            b_pos += fwd(b_yaw) * (3.0 if run else 1.7) * spdm * DT
            if d < 4.2 or b_t > 150: boss_choose()
        "strafe":
            b_anim = "Running_Strafe_Left" if b_strafe > 0 else "Running_Strafe_Right"; b_anim_t = b_t * DT * 0.6
            b_yaw = turn(b_yaw, face, deg_to_rad(150) * DT)
            b_pos += fwd(b_yaw + PI / 2 * b_strafe) * 1.2 * DT
            if b_t > 30 + rng.randi() % 30: boss_choose()
        "attack":
            var mv: Dictionary = MOVES[b_move]; var anim: String = mv["anim"]
            var L := anim_len(b_ap, anim); var a0: float = active[anim][0]; var a1: float = active[anim][1]
            if FAIR and mv.get("jump", false): a0 = maxf(a0, a1 - 0.2)
            if mv.has("a0min"): a0 = maxf(a0, float(mv["a0min"]))     # the measured swing starts too early to be fair
            var trk := 300.0 if HARD else 200.0
            if HARD and not NOREAD and not b_read and b_anim_t < a0 and p_state == "roll" and p_t <= 2 and (a0 - b_anim_t) / (float(mv["speed"]) * spdm) < 0.5 and (not FAIR or (a0 - b_anim_t) / (float(mv["speed"]) * spdm) > 0.25):
                b_read = true                                # roll reading: hold the swing so it lands as the i-frames end
                if rng.randf() < 0.6:
                    b_hold = 14 - p_t + rng.randi_range(0, 4); b_hold_at = b_anim_t
            if b_hold > 0 and b_anim_t >= b_hold_at:
                b_hold -= 1                                  # delayed swing: the wind-up freezes, tracking the player
                b_yaw = turn(b_yaw, face, deg_to_rad(trk) * DT)
            else:
                b_anim_t = min(L, b_anim_t + DT * float(mv["speed"]) * spdm)
                if mv.has("loops") and b_anim_t >= L - 1e-4 and b_loop < int(mv["loops"]) - 1:
                    b_loop += 1; b_anim_t = 0.0; b_hit_done = false
            b_anim = anim
            if b_anim_t < a0:
                b_yaw = turn(b_yaw, face, deg_to_rad(trk) * DT)
                var pre := maxf(a0, 0.1)
                b_pos += fwd(b_yaw) * b_lunge * (DT * float(mv["speed"]) * spdm / pre) * (0.0 if b_hold > 0 else 1.0) * (3.0 if BUG == "slide" else 1.0)
            elif b_anim_t <= a1:
                b_yaw = turn(b_yaw, face, deg_to_rad(80.0 if HARD else 30.0) * DT)
                if not b_hit_done: boss_hit_check(float(mv["dmg"]) * DMG_X)
                if HARD and mv.get("ring", false) and b_anim_t + DT * float(mv["speed"]) * spdm > a1 and b_loop == 0:
                    var tip: Vector3 = blade(b_axe, b_skel, "RightHand")[1]
                    if REALHB and b_move == "stomp": tip = b_pos          # a stomp shakes the ground around the boss
                    rings.append([Vector3(tip.x, 0, tip.z), 0.3, false]); b_loop = 99     # shockwave where the axe lands
            if b_anim_t >= L - 1e-4:
                if b_queue.size() == 0: b_recover = rng.randi_range(10, 28) if HARD else rng.randi_range(18, 40)
                b_state = "idle"; b_t = 0; boss_choose()
    if b_state != "attack": b_anim_t = b_anim_t if b_state == "attack" else b_anim_t
    if b_pos.length() > ARENA_R: b_pos = b_pos.normalized() * ARENA_R
    # bodies don't overlap
    var sep := p_pos - b_pos; sep.y = 0
    var minsep := (1.4 if DUEL else 1.6) if HARD else 2.0
    if sep.length() < minsep:
        p_pos = b_pos + sep.normalized() * minsep
    step_rings()

func step_rings():
    var keep := []
    for r in rings:
        r[1] += 9.0 * DT
        var d := Vector2(p_pos.x - r[0].x, p_pos.z - r[0].z).length()
        if not r[2] and absf(d - r[1]) < 0.45 and p_state != "dead":
            r[2] = true
            if p_iframes() or (FAIR and p_state == "roll"): events["dodged"] = true     # v3: a roll that is still low clears the wave
            elif p_state == "guard": p_st -= 25.0; p_hp -= 3.0; events["blocked"] = true
            else:
                p_hp -= 20.0; events["hit_taken"] = 20.0; p_state = "hitstun"; p_t = 0; p_buf = []
                if p_hp <= 0: p_hp = 0; p_state = "dead"; p_t = 0; done = true; outcome = "death"
        if r[1] < 6.5: keep.append(r)
    rings = keep
    if ring_mesh != null:
        ring_mesh.visible = rings.size() > 0
        if rings.size() > 0:
            ring_mesh.position = rings[0][0] + Vector3(0, 0.15, 0); ring_mesh.scale = Vector3(rings[0][1], 1.0, rings[0][1])

func body_seg_player() -> Array:
    return [p_pos + Vector3(0, 0.3 * P_SC, 0), p_pos + Vector3(0, 1.6 * P_SC, 0)]

func body_seg_boss() -> Array:
    return [b_pos + Vector3(0, 0.4 * S, 0), b_pos + Vector3(0, 1.3 * S, 0)]

func boss_hitbox() -> Array:
    # [elbow, grip, tip]: the forearm and the whole haft hit too, as in souls games (no safe pocket inside the swing arc)
    var bl := blade(b_axe, b_skel, "RightHand")
    var bi := b_skel.find_bone("RightLowerArm")
    var el: Vector3 = (b_skel.global_transform * b_skel.get_bone_global_pose(bi).origin) if bi >= 0 else bl[0]
    var hi := b_skel.find_bone("RightHand")
    var gr: Vector3 = (b_skel.global_transform * b_skel.get_bone_global_pose(hi).origin) if hi >= 0 else bl[0]
    return [el, gr, bl[1]]

func hb_dist(hb: Array, bs: Array) -> float:
    return minf(seg_dist(hb[0], hb[1], bs[0], bs[1]), seg_dist(hb[1], hb[2], bs[0], bs[1]))

func boss_hit_dist() -> float:
    var bs := body_seg_player()
    if not REALHB:
        var bl := blade(b_axe, b_skel, "RightHand"); return seg_dist(bl[0], bl[1], bs[0], bs[1])
    var hb := boss_hitbox(); var dmin := hb_dist(hb, bs)
    if b_prev_hb.size() == 3:              # swept: also test the in-between poses (a fast swing can't skip over the body)
        for k in [0.25, 0.5, 0.75]:
            var mid := [b_prev_hb[0].lerp(hb[0], k), b_prev_hb[1].lerp(hb[1], k), b_prev_hb[2].lerp(hb[2], k)]
            dmin = minf(dmin, hb_dist(mid, bs))
    b_prev_hb = hb
    return dmin

func boss_hit_check(dmg: float):
    render_actors()
    if boss_hit_dist() > HIT_R: return
    if BUG == "pocket" and (p_pos - b_pos).length() < 2.2: return
    b_hit_done = true
    if p_iframes():
        events["dodged"] = true; return
    if p_state == "dead": return
    var to_b := (b_pos - p_pos).normalized()
    if p_state == "guard" and fwd(p_yaw).dot(to_b) > 0.4:
        p_st -= dmg * 1.3; events["blocked"] = true
        p_hp -= dmg * 0.15
        if p_st < 0:
            p_st = 0; p_state = "guardbreak"; p_t = 0
    else:
        p_hp -= dmg; events["hit_taken"] = dmg
        p_state = "hitstun"; p_t = 0; p_buf = []
    if p_hp <= 0:
        p_hp = 0; p_state = "dead"; p_t = 0; done = true; outcome = "death"

func player_hit_check():
    if p_hit_done or not (p_state in ["light", "heavy"]): return
    var anim := "1H_Melee_Attack_Slice_Horizontal" if p_state == "light" else "1H_Melee_Attack_Chop"
    var w: Array = active[anim]
    if p_anim_t < w[0] or p_anim_t > w[1]: return
    render_actors()
    var bl := blade(p_sword, p_skel, "RightHand"); var bs := body_seg_boss()
    if seg_dist(bl[0], bl[1], bs[0], bs[1]) > 0.5 * S * 0.6: return
    p_hit_done = true
    var kind := p_state
    var dmg: float = P_DMG[kind] * DMG_P
    if b_stun > 0 and kind == "light" and fwd(b_yaw).dot((p_pos - b_pos).normalized()) > 0.0:
        dmg *= 3.5; b_stun = 1; events["critical"] = true           # riposte ends the stance break
    b_hp -= dmg; events["hit_dealt"] = dmg
    if b_stun == 0:
        b_stance -= P_STANCE[kind] * DMG_P; b_stance_t = t
        if b_stance <= 0:
            b_stun = 90; b_state = "stunned"; b_t = 0; b_queue = []; events["stance_break"] = true
    if b_hp <= B_HP * 0.5 and phase == 1: phase = 2
    if b_hp <= 0:
        b_hp = 0; done = true; outcome = "win"

func sim_frame(a: int):
    if done:
        t += 1; step_player_dead_or_idle(); render_actors(); return
    player_input(a)
    step_player()
    step_boss()
    player_hit_check()
    t += 1
    if t >= 30 * TLIMIT: done = true; outcome = "timeout"
    render_actors()

func step_player_dead_or_idle():
    p_t += 1
    if p_state == "dead": p_anim = "Death_A"; p_anim_t = min(anim_len(p_ap, "Death_A"), p_t * DT)
    if outcome == "win":
        b_anim = "Death_A"; b_anim_t = min(anim_len(b_ap, "Death_A"), b_t * DT); b_t += 1

func render_actors():
    player.position = p_pos; player.rotation.y = p_yaw
    boss.position = b_pos; boss.rotation.y = b_yaw
    pose(p_ap, p_anim, p_anim_t)
    pose_boss()

func ray_in_circle(p: Vector3, d: Vector3, r: float) -> float:
    # largest t >= 0 with |p + d t| <= r in the floor plane
    var px := Vector2(p.x, p.z); var dv := Vector2(d.x, d.z).normalized()
    var b := px.dot(dv); var c := px.dot(px) - r * r
    var disc := b * b - c
    if disc < 0: return 0.0
    return maxf(0.0, -b + sqrt(disc))

var cam_side := 1.0

func update_camera():
    var away := (p_pos - b_pos); away.y = 0
    if away.length() < 0.1: away = Vector3(0, 0, 1)
    away = away.normalized()
    if rp_path != "": away = away.rotated(Vector3.UP, deg_to_rad(35))   # replay: three-quarter view so rolls read sideways against the boss
    var target := cam.position
    # pull back along the lock-on line as far as the courtyard allows (up to 6 m)
    # with a wall behind: swing round the player (up to 100 degrees off the lock-on line) to where there is room,
    # preferring small swings, rather than diving into the player's back
    var best_dir := away; var best_score := -1e9; var best_t := 0.0; var best_deg := 0
    for deg in [0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100]:
        var dv := away.rotated(Vector3.UP, deg_to_rad(deg))
        var tr := minf(ray_in_circle(p_pos, dv, ARENA_R - 0.6), 6.0)
        var sc := tr - 0.02 * absf(deg) + (0.15 if sign(deg) == sign(cam_side) else 0.0)
        if sc > best_score: best_score = sc; best_dir = dv; best_t = tr; best_deg = deg
    if best_deg != 0: cam_side = sign(best_deg)
    var dist := clampf(best_t, 0.8, 6.0)
    var want := p_pos + best_dir * dist + Vector3(0, 3.0 + 0.45 * (7.0 - dist), 0) + best_dir.cross(Vector3.UP) * 0.8
    cam.position = want if t < 2 else target.lerp(want, 0.25)
    cam.look_at((p_pos * 0.45 + b_pos * 0.55) + Vector3(0, 2.6, 0), Vector3.UP)

# ---------------------------------------------------------------- observation / bridge
func obs() -> Dictionary:
    if BLEND > 0: pose_boss()
    var bones := []
    for bn in ["Head", "RightHand", "LeftHand", "LeftFoot", "RightFoot", "Chest"]:
        var bi := b_skel.find_bone(bn)
        var w := b_skel.global_transform * b_skel.get_bone_global_pose(bi).origin
        bones.append([w.x, w.y, w.z])
    var bl := blade(b_axe, b_skel, "RightHand")
    var o := {"var_fp": VAR_FP, "var_err": VAR_ERR, "var_spd": VAR_SPD, "var_spdmax": VAR_SPDMAX, "t": t, "player_xy": [p_pos.x, p_pos.z], "player_yaw": p_yaw, "player_state": p_state, "player_t": p_t,
        "free": p_free(), "iframes": p_iframes(), "player_hp": p_hp, "stamina": p_st, "flasks": p_flasks,
        "boss_xy": [b_pos.x, b_pos.z], "boss_yaw": b_yaw, "boss_anim": ANIM_IDS.get(b_anim, -1), "boss_anim_name": b_anim,
        "boss_move": b_move if b_state == "attack" else b_state, "boss_t": b_t, "boss_anim_time": b_anim_t, "boss_serial": b_serial,
        "boss_hp": b_hp, "boss_hp_max": B_HP, "phase": phase, "boss_stun": b_stun, "boss_bones": bones,
        "blade": [[bl[0].x, bl[0].y, bl[0].z], [bl[1].x, bl[1].y, bl[1].z]],
        "rings": rings.map(func(r): return [r[0].x, r[0].z, r[1]]),
        "events": events, "done": done, "outcome": outcome, "strike_in": strike_in()}
    return o

func strike_in() -> float:
    # seconds until the current swing's active frames start (negative once it has started; 99 when not attacking)
    if b_state != "attack" or not MOVES.has(b_move): return 99.0
    var mv: Dictionary = MOVES[b_move]; var a0: float = active[mv["anim"]][0]
    if FAIR and mv.get("jump", false): a0 = maxf(a0, active[mv["anim"]][1] - 0.2)
    if mv.has("a0min"): a0 = maxf(a0, float(mv["a0min"]))
    var spdm := 1.15 if phase == 2 else 1.0
    return (a0 - b_anim_t) / (float(mv["speed"]) * spdm) + float(maxi(b_hold, 0)) * DT

func read_line() -> String:
    var buf := ""
    while true:
        peer.poll()
        if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED: return ""
        var n := peer.get_available_bytes()
        if n > 0:
            var s := peer.get_utf8_string(n)
            buf += s
            if buf.ends_with("\n"): return buf.strip_edges()
        else:
            OS.delay_usec(50)
    return ""

func handle_command() -> bool:
    var line := read_line()
    if line == "": peer = null; return false
    var msg = JSON.parse_string(line)
    if msg == null: return false
    if msg["cmd"] == "reset":
        if msg.has("var"): apply_variant(int(msg["var"]))       # per-fight boss variant (domain randomisation)
        reset_fight(int(msg.get("seed", 0))); frames_left = 0
        send(obs()); return false
    if msg["cmd"] == "step":
        cur_action = int(msg["a"]); frames_left = int(msg.get("n", 1)); events = {}
        return true
    if msg["cmd"] == "shot":       # vision data (movie mode): save the rendered frame + projected boxes for labels
        var img := get_viewport().get_texture().get_image()
        var W := int(msg.get("w", 320)); var H := int(msg.get("h", 180))
        var vr := get_viewport().get_visible_rect().size
        var sx := float(W) / vr.x; var sy := float(H) / vr.y
        img.resize(W, H, Image.INTERPOLATE_BILINEAR); img.save_png(String(msg["path"]))
        var r := {"boss_box": skel_box(b_skel, sx, sy), "player_box": skel_box(p_skel, sx, sy)}
        var bl := blade(b_axe, b_skel, "RightHand"); var wp := []
        for q in bl:
            if cam.is_position_behind(q): wp.append(null)
            else:
                var u := cam.unproject_position(q); wp.append([u.x * sx, u.y * sy])
        r["weapon"] = wp
        r["vp"] = [vr.x, vr.y]
        send(r); return false
    if msg["cmd"] == "probe":      # hit-coverage probe: the boss does one move at a standing player (no rolls, no reads)
        reset_fight(int(msg.get("seed", 0)))
        var dd := float(msg["d"]); var ang := deg_to_rad(float(msg.get("ang", 0.0)))
        b_pos = Vector3.ZERO; b_yaw = 0.0; p_pos = fwd(ang) * dd; p_yaw = yaw_to(p_pos, b_pos)
        b_recover = 0; b_queue = []; start_move(String(msg["move"])); b_hold = 0; b_hold_at = -1.0
        var hp0 := p_hp; var mind := 99.0; var n := 0
        while b_state == "attack" and n < 400 and not done:
            p_state = "idle"; p_t = 0; p_pos = b_pos + fwd(yaw_to(b_pos, p_pos)) * maxf((p_pos - b_pos).length(), 0.0)
            sim_frame(0); n += 1
            var mv: Dictionary = MOVES[b_move]; var w: Array = active[mv["anim"]]
            if b_anim_t >= w[0] and b_anim_t <= w[1]:
                mind = minf(mind, boss_hit_dist())
            if p_hp < hp0: break
        var extra := 0
        while rings.size() > 0 and extra < 40 and p_hp >= hp0:
            p_state = "idle"; step_rings(); extra += 1
        send({"hit": p_hp < hp0, "dmg": hp0 - p_hp, "min_dist": mind, "d_end": (p_pos - b_pos).length(), "frames": n}); return false
    if msg["cmd"] == "info":       # the boss's current moveset (for analysis only; the agent never calls this)
        send({"moves": MOVES, "near": STRINGS_NEAR, "mid": STRINGS_MID, "active": active}); return false
    if msg["cmd"] == "quit":
        get_tree().quit(); return false
    return false

func skel_box(sk: Skeleton3D, sx: float, sy: float):
    var x0 := 1e9; var y0 := 1e9; var x1 := -1e9; var y1 := -1e9; var n := 0
    for i in sk.get_bone_count():
        var w := sk.global_transform * sk.get_bone_global_pose(i).origin
        if cam.is_position_behind(w): continue
        var u := cam.unproject_position(w); n += 1
        x0 = min(x0, u.x); y0 = min(y0, u.y); x1 = max(x1, u.x); y1 = max(y1, u.y)
    if n == 0: return null
    return [x0 * sx, y0 * sy, x1 * sx, y1 * sy]

func send(o: Dictionary):
    peer.put_data((JSON.stringify(o) + "\n").to_utf8_buffer())

func one_frame():
    # buttons apply on the first frame of a step; the direction (and guard) is held for the whole step
    var a := cur_action
    sim_frame(a)
    if cur_action % 6 in [1, 2, 4, 5]: cur_action = (cur_action / 6) * 6 + 0
    frames_left -= 1
    if frames_left == 0: send(obs())

func _process(_delta):
    if mode == "replay":
        replay_frame(); return
    if mode == "human":
        human_process(_delta); return
    if mode == "demo":
        sim_frame(demo_policy()); update_camera(); update_hud(); return
    if peer == null:
        if server.is_connection_available(): peer = server.take_connection(); peer.set_no_delay(true)
        else: return
    if mode == "movie":
        while frames_left == 0 and peer != null:
            if not handle_command() and peer == null: return
        if peer != null and frames_left > 0: one_frame()
        update_camera(); update_hud(); return
    var t0 := Time.get_ticks_msec()
    while Time.get_ticks_msec() - t0 < 200 and peer != null:
        if frames_left == 0:
            handle_command(); continue
        one_frame()

func demo_policy() -> int:
    # a scripted player for smoke tests: keep mid range, roll through swings, punish recoveries
    var d := (b_pos - p_pos).length()
    if b_state == "attack":
        var w: Array = active[MOVES[b_move]["anim"]]
        if b_anim_t > w[0] - 0.25 and b_anim_t < w[0] and d < 5.5: return 3 * 6 + 1
        return 5 * 6 + 0 if d < 3.5 else 0
    if b_state == "idle" and b_recover > 8 and d < 2.6: return 2
    if d > 2.4: return 1 * 6
    return 0

# ---------------------------------------------------------------- human play (reference traces)
# godot --path godot_arena -- mode=human boss=3 [out=path.jsonl] [fights=6]
# keys: WASD move (relative to the boss, lock-on), Space roll, J / left mouse light, L heavy, K / right mouse / Shift guard,
# E heal, Esc quit. Writes one row per 0.1 s in the same format as scripts/humanlike.py, plus one summary row per fight.
var h_path := "user://human_trace.jsonl"
var h_max := 6
var h_file: FileAccess
var h_fight := 0
var h_acc := 0.0
var h_btn := 0
var h_win := {}
var h_end := -1
var h_info: Label

func human_start():
    h_file = FileAccess.open(h_path, FileAccess.READ_WRITE) if FileAccess.file_exists(h_path) else FileAccess.open(h_path, FileAccess.WRITE)
    if h_file == null: push_error("cannot open " + h_path); get_tree().quit(); return
    h_file.seek_end()
    print("HUMAN TRACE -> ", ProjectSettings.globalize_path(h_path))
    h_info = Label.new(); h_info.position = Vector2(560, 20)
    h_info.text = "WASD move   Space roll   J/LMB light   L heavy   K/RMB/Shift guard   E heal"
    var cl := CanvasLayer.new(); add_child(cl); cl.add_child(h_info)
    reset_fight(9200 + h_fight)

func _unhandled_input(ev):
    if mode != "human": return
    if ev is InputEventKey and ev.pressed and not ev.echo:
        match ev.physical_keycode:
            KEY_SPACE: h_btn = 1
            KEY_J: h_btn = 2
            KEY_L: h_btn = 5
            KEY_E: h_btn = 4
            KEY_ESCAPE: h_file.close(); get_tree().quit()
    elif ev is InputEventMouseButton and ev.pressed and ev.button_index == MOUSE_BUTTON_LEFT:
        h_btn = 2

func human_dir() -> int:
    var f := int(Input.is_physical_key_pressed(KEY_W)) - int(Input.is_physical_key_pressed(KEY_S))
    var l := int(Input.is_physical_key_pressed(KEY_A)) - int(Input.is_physical_key_pressed(KEY_D))
    # d: 1 toward the boss, counter-clockwise in yaw; with the camera behind the player, +90 degrees (3) is screen-left
    var table := {Vector2i(1, 0): 1, Vector2i(1, 1): 2, Vector2i(0, 1): 3, Vector2i(-1, 1): 4, Vector2i(-1, 0): 5,
        Vector2i(-1, -1): 6, Vector2i(0, -1): 7, Vector2i(1, -1): 8}
    return table.get(Vector2i(f, l), 0)

func h_label(a: int) -> String:
    var dn := ["", "fwd", "fwd-left", "left", "back-left", "back", "back-right", "right", "fwd-right"]
    var bn := ["none", "roll", "light", "guard", "heal", "heavy"]
    var d: int = a / 6
    return (dn[d] + "+" if d > 0 else "") + bn[a % 6]

func human_process(delta: float):
    h_acc += delta
    var n := 0
    while h_acc >= DT and n < 4:
        h_acc -= DT; n += 1
        var a := human_dir() * 6 + h_btn
        if h_btn == 0 and (Input.is_physical_key_pressed(KEY_K) or Input.is_physical_key_pressed(KEY_SHIFT) or Input.is_mouse_button_pressed(MOUSE_BUTTON_RIGHT)):
            a = human_dir() * 6 + 3
        h_btn = 0
        if t % 3 == 0:
            var dd := p_pos - b_pos
            var rel := atan2(dd.z, dd.x) - (PI / 2 - b_yaw)
            h_win = {"fight": h_fight, "t": t, "d": snappedf(Vector2(dd.x, dd.z).length(), 0.01),
                "side": int(round(rad_to_deg(wrapf(rel, -PI, PI)))), "boss": b_move if b_state == "attack" else b_state,
                "boss_t": snappedf(b_anim_t, 0.01), "me": p_state, "free": p_free(), "a": a, "hp0": p_hp, "bhp0": b_hp}
        elif a % 6 in [1, 2, 4, 5] and h_win.get("a", 0) % 6 in [0, 3]:
            h_win["a"] = a          # a press anywhere in the 0.1 s window is that window's action
        var was_done := done
        var st0 := p_state
        sim_frame(a)
        if p_state in ["roll", "light", "heavy", "heal"] and (p_state != st0 or p_t <= 1) and not h_win.is_empty():
            h_win["started"] = p_state        # includes presses buffered while locked, which start when I am free
            h_win["sd"] = a / 6
        if t % 3 == 0 and not h_win.is_empty() and not was_done:
            var r := h_win.duplicate()
            r["act"] = h_label(r["a"]) if r["free"] else "-"
            if r.has("started"):
                var dl := h_label(int(r["sd"]) * 6)
                r["act"] = (dl.substr(0, dl.length() - 4) if int(r["sd"]) > 0 else "") + String(r["started"])
                r["free"] = true; r.erase("started"); r.erase("sd")
            r["hp"] = int(round(r["hp0"])); r["bhp"] = int(round(r["bhp0"]))
            r["took"] = int(round(r["hp0"] - p_hp)) if p_hp < r["hp0"] else 0
            r["dealt"] = int(round(r["bhp0"] - b_hp)) if b_hp < r["bhp0"] else 0
            r.erase("hp0"); r.erase("bhp0"); r.erase("a")
            h_file.store_line(JSON.stringify(r))
        if done and h_end < 0:
            h_end = t
            h_file.store_line(JSON.stringify({"summary": true, "fight": h_fight, "outcome": outcome, "dmg": 1.0 - b_hp / B_HP, "player_hp": p_hp}))
            h_file.flush()
        if done and t - h_end > 75:
            h_fight += 1; h_end = -1
            if h_fight >= h_max: h_file.close(); get_tree().quit(); return
            reset_fight(9200 + h_fight)
    update_camera(); update_hud()
    h_info.text = "fight %d/%d   WASD move   Space roll   J/LMB light   L heavy   K/RMB/Shift guard   E heal" % [h_fight + 1, h_max]


# ---------------------------------------------------------------- replay of SoulsSim fights (souls_sim/render.py)
# godot --path godot_arena2 --write-movie out.avi -- mode=replay file=fight.jsonl
# One JSON line per 30 Hz frame, written by the batched simulator: positions, yaws, states, the boss's move clip and its
# timing (wind-up / hold / active / recovery), health, and the agent's current plan (shown on screen).
var rp_path := ""
var rp_frames := []
var rp_i := 0
var rp_label: Label
var rp_label2: Label
var rp_gait := 0.0
const RP_SC := 1.125      # sim arena radius 12 m -> this courtyard's 13.5 m

func replay_start():
    var f := FileAccess.open(rp_path, FileAccess.READ)
    while f and not f.eof_reached():
        var ln := f.get_line()
        if ln.length() > 2: rp_frames.append(JSON.parse_string(ln))
    var cl := CanvasLayer.new(); add_child(cl)
    rp_label = Label.new(); rp_label.position = Vector2(30, 80); rp_label.add_theme_font_size_override("font_size", 18); cl.add_child(rp_label)
    rp_label2 = Label.new(); rp_label2.position = Vector2(560, 20); rp_label2.add_theme_font_size_override("font_size", 16); cl.add_child(rp_label2)
    B_HP = 1.0

func replay_frame():
    if rp_i >= rp_frames.size():
        get_tree().quit(); return
    var d: Dictionary = rp_frames[rp_i]; rp_i += 1; t = rp_i
    p_pos = Vector3(d["pp"][0], 0, d["pp"][1]) * RP_SC; b_pos = Vector3(d["bp"][0], 0, d["bp"][1]) * RP_SC
    p_yaw = d["py"]; b_yaw = d["by"]
    var pt: float = d["pt"] * DT
    match String(d["ps"]):
        "idle":
            var mv: float = d.get("pv", 0.0)
            if mv < 0.3: p_anim = "Idle"
            else:
                var rel: float = d.get("prel", 0.0)
                if abs(rel) < PI / 4: p_anim = "Running_A"
                elif abs(rel) > 3 * PI / 4: p_anim = "Walking_Backwards"
                else: p_anim = "Running_Strafe_Left" if rel > 0 else "Running_Strafe_Right"
            p_anim_t = t * DT
        "guard": p_anim = "Blocking"; p_anim_t = pt
        "roll":
            var rr: float = d.get("prel", 0.0)          # roll animation follows the roll direction relative to the boss
            if abs(rr) < PI / 4: p_anim = "Dodge_Forward"
            elif abs(rr) > 3 * PI / 4: p_anim = "Dodge_Backward"
            else: p_anim = "Dodge_Left" if rr > 0 else "Dodge_Right"
            p_anim_t = min(0.4, pt * 0.6)
        "light": p_anim = "1H_Melee_Attack_Slice_Horizontal"; p_anim_t = anim_len(p_ap, p_anim) * clampf(pt / (float(d.get("pdur", 28)) * DT), 0, 1)
        "heavy": p_anim = "1H_Melee_Attack_Chop"; p_anim_t = anim_len(p_ap, p_anim) * clampf(pt / (float(d.get("pdur", 49)) * DT), 0, 1)
        "heal": p_anim = "Use_Item"; p_anim_t = min(anim_len(p_ap, "Use_Item"), pt * 0.9)
        "stun": p_anim = "Hit_A"; p_anim_t = min(anim_len(p_ap, "Hit_A"), pt)
        "dead": p_anim = "Death_A"; p_anim_t = min(anim_len(p_ap, "Death_A"), pt)
    match String(d["bs"]):
        "atk":
            var anim: String = d["ba"]; var L := anim_len(b_ap, anim)
            var a0: float = active[anim][0]; var a1: float = active[anim][1]; var seg: int = d["seg"]; var x: float = d["segt"]
            if seg == 0: b_anim_t = a0 * clampf(x / max(1.0, float(d["wind"])), 0, 1)
            elif seg == 1: b_anim_t = a0 - 0.02 * sin(x * 0.5)          # held wind-up (delayed swing): hold the pose
            elif seg == 2: b_anim_t = a0 + (a1 - a0) * clampf(x / max(1.0, float(d["act"])), 0, 1)
            else: b_anim_t = a1 + (L - a1) * clampf(x / max(1.0, float(d["rec"])), 0, 1)
            b_anim = anim
        "broken": b_anim = "Hit_B"; b_anim_t = min(anim_len(b_ap, "Hit_B") * 0.6, d["bt"] * DT * 0.4)
        "dead": b_anim = "Death_A"; b_anim_t = min(anim_len(b_ap, "Death_A"), d["bt"] * DT)
        _:
            var bvv: float = d.get("bv", 0.0)           # walk / run by actual speed, playback scaled to the ground speed (no skating)
            if bvv > 3.2: b_anim = "Running_A"; rp_gait += DT * clampf(bvv / 5.0, 0.7, 1.4); b_anim_t = rp_gait
            elif bvv > 0.4: b_anim = "Walking_D_Skeletons"; rp_gait += DT * clampf(bvv / 2.0, 0.6, 1.4); b_anim_t = rp_gait
            else: b_anim = "Idle"; b_anim_t = t * DT
    render_actors(); update_camera()
    p_hp = d["php"]; b_hp = d["bhp"]; p_st = d.get("pst", 100.0); p_flasks = d.get("fl", 0); b_stun = 1 if d["bs"] == "broken" else 0
    update_hud()
    rp_label.text = d.get("txt", ""); rp_label2.text = d.get("txt2", "")
