extends Node
## RL bridge for Cat's Godot 4 Souls-Like Template (public domain). Autoload; active when launched with `-- rl=1 port=N`.
## Protocol (newline JSON over TCP, same as our arena): {"cmd":"reset","seed":S} | {"cmd":"step","mx":x,"my":y,"btn":"light|heavy|evade|guard|heal|","n":k}
## Each step holds the stick for k physics frames (60 Hz). One fight: the player against the nearest enemy, until one dies or time runs out.

var active := false
var server := TCPServer.new()
var peer: StreamPeerTCP = null
var buf := ""
var pending: Dictionary = {}
var frames_left := 0
var player: Node3D = null
var enemy: Node3D = null
var guard_held := false
var t := 0
var enemy_state_t := 0
var last_enemy_state := -1
var resetting := 0
var old_scene: Node = null
var knob := {"ehp": 1.0, "ecd": 1.0, "php": 1.0}

func _ready():
	for a in OS.get_cmdline_user_args():
		var kv := a.split("=")
		if kv[0] == "rl": active = kv[1] == "1"
		elif kv[0] == "port": server.listen(int(kv[1]), "127.0.0.1")
		elif kv[0] in knob: knob[kv[0]] = float(kv[1])
	if not active: return
	process_mode = Node.PROCESS_MODE_ALWAYS
	AudioServer.set_bus_mute(0, true)

func _physics_process(_d):
	if not active: return
	if peer == null and server.is_connection_available(): peer = server.take_connection()
	if resetting > 0:
		# the reload is deferred and can take many frames under load: wait for the new scene, then let it settle
		var cs := get_tree().current_scene
		if cs == null or cs == old_scene or not is_instance_valid(cs): return
		resetting -= 1
		if resetting == 0: _finish_reset()
		return
	if frames_left > 0:
		frames_left -= 1; t += 1
		_track_enemy()
		if frames_left == 0:
			_release_oneshots()
			_reply(_state())
		return
	if peer == null: return
	peer.poll()
	if peer.get_available_bytes() > 0: buf += peer.get_utf8_string(peer.get_available_bytes())
	var i := buf.find("\n")
	if i < 0: return
	var line := buf.substr(0, i); buf = buf.substr(i + 1)
	var m: Dictionary = JSON.parse_string(line)
	match m.get("cmd", ""):
		"quit": get_tree().quit()
		"reset":
			seed(int(m.get("seed", 0)))
			_set_guard(false)
			old_scene = get_tree().current_scene
			get_tree().reload_current_scene()
			resetting = 6
		"step": _apply(m)

func _finish_reset():
	var scene := get_tree().current_scene
	player = get_tree().get_first_node_in_group("Player")
	var enemies := []
	for c in scene.get_children():
		if c.name.begins_with("CharacterBodyEnemyBase"): enemies.append(c)
	# keep one enemy (the first), remove the rest so the fight is one-on-one
	enemy = enemies[0] if enemies.size() > 0 else null
	for e in enemies:
		if e != enemy: e.queue_free()
	if enemy and player:
		var off := Vector3(randf_range(-1, 1), 0, randf_range(-1, 1)).normalized() * 4.0
		player.global_position = enemy.global_position + off
		if enemy.has_method("set_target"): enemy.set_target(player)
		# difficulty knobs (variants): enemy health, enemy attack cooldown, player health
		_apply_enemy_knobs()
		var ph = player.get("health_system")
		if ph: ph.total_health = max(1, int(round(ph.total_health * knob["php"]))); ph.current_health = ph.total_health
	_tap("strafe_target")
	t = 0; enemy_state_t = 0; last_enemy_state = -1; last_ehp = _hp(enemy) if enemy else 0.0; last_es = enemy.current_state if enemy else 5
	_reply(_state())

func _apply(m: Dictionary):
	var mx := float(m.get("mx", 0)); var my := float(m.get("my", 0))
	_axis("move_right", "move_left", mx); _axis("move_up", "move_down", my)
	var b: String = m.get("btn", "")
	_set_guard(b == "guard")
	match b:
		"light": _press("use_weapon_light")
		"heavy": _press("use_weapon_strong")
		"evade": _press("dodge_dash")
		"heal": _press("use_item")
	frames_left = max(1, int(m.get("n", 6)))

var oneshots := []
func _press(a: String):
	var ev := InputEventAction.new(); ev.action = a; ev.pressed = true; Input.parse_input_event(ev); Input.action_press(a); oneshots.append(a)
func _release_oneshots():
	for a in oneshots:
		var ev := InputEventAction.new(); ev.action = a; ev.pressed = false; Input.parse_input_event(ev); Input.action_release(a)
	oneshots = []
func _tap(a: String):
	_press(a); _release_oneshots()
func _set_guard(on: bool):
	if on == guard_held: return
	guard_held = on
	var ev := InputEventAction.new(); ev.action = "use_gadget_light"; ev.pressed = on; Input.parse_input_event(ev)
	if on: Input.action_press("use_gadget_light")
	else: Input.action_release("use_gadget_light")
func _axis(pos: String, neg: String, v: float):
	Input.action_release(pos); Input.action_release(neg)
	if v > 0.1: Input.action_press(pos, minf(v, 1.0))
	elif v < -0.1: Input.action_press(neg, minf(-v, 1.0))

var last_ehp := 1.0
var last_es := 0
var lost_enemy := 0
func _track_enemy():
	if enemy and is_instance_valid(enemy):
		last_ehp = _hp(enemy); last_es = enemy.current_state
		var s: int = enemy.current_state
		if s != last_enemy_state: last_enemy_state = s; enemy_state_t = 0
		else: enemy_state_t += 1

func _hp(n: Node) -> float:
	if n == null or not is_instance_valid(n): return 0.0
	var h = n.get("health_system")
	if h == null: return 1.0
	return float(h.current_health) / max(1.0, float(h.total_health))

func _refind_enemy():
	# under load the level can rebuild its enemies after our reset; re-acquire the one nearest the player
	var scene := get_tree().current_scene
	if scene == null or player == null: return
	var best = null; var bd := 1e9
	for c in scene.get_children():
		if c.name.begins_with("CharacterBodyEnemyBase") and not c.is_queued_for_deletion():
			var d: float = c.global_position.distance_to(player.global_position)
			if d < bd: bd = d; best = c
	if best:
		enemy = best
		for c in scene.get_children():
			if c != enemy and c.name.begins_with("CharacterBodyEnemyBase"): c.queue_free()
		if enemy.has_method("set_target"): enemy.set_target(player)
		_apply_enemy_knobs()

func _apply_enemy_knobs():
	if enemy.has_meta("rl_knobbed"): return
	enemy.set_meta("rl_knobbed", true)
	var eh = enemy.get("health_system")
	if eh: eh.total_health = int(round(eh.total_health * knob["ehp"])); eh.current_health = eh.total_health
	enemy.attack_cooldown_time *= knob["ecd"]
	var ct = enemy.get("combat_timer")
	if ct: ct.wait_time = enemy.attack_cooldown_time

func _state() -> Dictionary:
	if player == null or not is_instance_valid(player) or not player.is_inside_tree(): player = get_tree().get_first_node_in_group("Player")
	if (enemy == null or not is_instance_valid(enemy) or not enemy.is_inside_tree()) and last_ehp > 0.0 and last_es != 5: _refind_enemy()
	var ok_e := enemy != null and is_instance_valid(enemy) and enemy.is_inside_tree()
	var p := player.global_position if player else Vector3.ZERO
	var e := enemy.global_position if ok_e else p
	# an enemy that vanished without dying (scene churn) is not a win: report its last known state
	if not ok_e and last_ehp > 0.0 and last_es != 5: lost_enemy += 1
	var ehp := _hp(enemy) if ok_e else last_ehp
	var es: int = enemy.current_state if ok_e else last_es
	return {"t": t, "p": [p.x, p.z], "pyaw": player.global_rotation.y if player else 0.0, "php": _hp(player),
		"pstate": player.current_state if player else 0, "guard": guard_held,
		"e": [e.x, e.z], "eyaw": enemy.global_rotation.y if ok_e else 0.0, "ehp": ehp, "estate": es, "estate_t": enemy_state_t, "lost": lost_enemy,
		"done": (ehp <= 0.0 or es == 5 or _hp(player) <= 0.0), "win": (ehp <= 0.0 or es == 5)}

func _reply(d: Dictionary):
	if peer: peer.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())
