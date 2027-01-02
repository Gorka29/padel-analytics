/* Reproductor web del informe de partido (T-053).
 *
 * Lee el informe JSON de `match_report` (schema_version 1.x) y, si se le da, el vídeo del partido, y los enseña
 * juntos. No calcula ninguna cifra: sólo da formato a las del informe igual que `report_markdown`. Tiempo del
 * informe = tiempo del vídeo. Sin red: informe y vídeo entran por selector de fichero. Script clásico (no módulo),
 * para que funcione desde el esquema file del navegador.
 */
(function () {
  "use strict";

  // <md-constants>
  const MD = {
    "DASH": "—",
    "DECIMALS": {
      "distance_m": 1,
      "mean_speed": 2,
      "max_speed": 2,
      "zone_pct": 1,
      "separation_mean_m": 2,
      "area_m2": 1,
      "positioning_pct": 1,
      "speed_kmh": 1,
      "duration_s": 2,
      "fps": 2,
      "gate_speed": 2,
      "min_dwell_s": 2,
      "zones_s": 1,
      "play_s": 1,
      "reliability_limit": 0,
      "tactics_pct": 1,
      "tactics_sep_m": 2,
      "tactics_limit": 2
    },
    "PLAYER_HEADER": ["Jugador", "Pareja", "Distancia (m)", "Vel. media en el suelo (m/s)",
      "Vel. máx. en el suelo (m/s)", "Red (%)", "Transición (%)", "Fondo (%)"],
    "TEAM_HEADER": ["Pareja", "Jugadores", "Separación media (m)", "Cobertura aprox. (m²)", "Ataque (%)",
      "Mixto (%)", "Defensa (%)", "Transiciones"],
    "SHOT_HEADER": ["Jugador", "Golpes", "Con velocidad", "Vel. horizontal media estimada, media (km/h)",
      "Vel. horizontal media estimada, máx. (km/h)"],
    "ZONES_HEADER": ["Jugador", "Mitad cercana: red (s)", "Mitad cercana: transición (s)",
      "Mitad cercana: fondo (s)", "Mitad lejana: red (s)", "Mitad lejana: transición (s)",
      "Mitad lejana: fondo (s)"],
    "ZONES_KEYS": [["near", "net"], ["near", "transition"], ["near", "defense"], ["far", "net"],
      ["far", "transition"], ["far", "defense"]],
    "ZONES_CAPTION": "Tiempo por mitad y zona del partido entero, con las pausas incluidas.",
    "PLAY_CAPTION": "Tiempo de juego por zona: sólo cuenta lo que pasa dentro de los puntos, con las dos mitades juntas.",
    "PLAY_SOURCE_LABELS": {
      "rallies": "rallies detectados",
      "serves": "saques detectados",
      "marks": "marcas del usuario"
    },
    "PLAY_AUTO": "Los puntos se han detectado automáticamente: faltan puntos y se cuelan pausas, así que los totales pueden quedarse cortos o pasarse.",
    "PLAY_UNAVAILABLE": {
      "player_absent": "No disponible: no se ha localizado al jugador en ningún momento del partido.",
      "no_ball_events": "No disponible: sin eventos de pelota.",
      "no_ball_presence": "No disponible: no se sabe en qué momentos se ve la pelota.",
      "no_sides": "No disponible: no se indicó qué pareja ocupa cada mitad de la pista.",
      "no_points": "No disponible: no hay ningún punto.",
      "no_play_position": "No disponible: el jugador no tiene ninguna posición dentro de los puntos."
    },
    "PLAY_HEADER": ["Jugador", "Juego en red (s)", "Juego en transición (s)", "Juego en fondo (s)",
      "Dentro de los puntos (s)", "Fuera de los puntos (s)"],
    "PLAY_OLD_SCHEMA": "Mapa de juego no disponible: este informe no trae el tiempo de juego; vuelve a generarlo con padel analyze.",
    "BALL_NONE": "Sin datos de la pelota: no hay golpes, rallies ni winners.",
    "NO_PRESENCE": "No disponibles: no se sabe en qué momentos se ve la pelota.",
    "WE_TITLE": "Winners y errores",
    "WE_HEADER": ["Jugador o pareja", "Winners", "Errores"],
    "UNATTRIBUTED_LABELS": [
      ["point_unknown", "punto sin causa o ganador conocidos"],
      ["last_hit_inferred", "último golpe no detectado"],
      ["hitter_half_mismatch", "último golpe en la mitad contraria"],
      ["last_hit_ambiguous", "golpes simultáneos"],
      ["last_hit_unassigned", "último golpe sin jugador"],
      ["team_mismatch", "pareja del jugador incoherente"]
    ],
    "WE_NOTE_TAIL": "Winner: el punto acaba en doble bote tras el último golpe del jugador; error: su último golpe acaba en la red, fuera o en la pared del campo rival sin botar. No se distingue error forzado de no forzado; los puntos sin atribuir no suman a nadie y cada pareja suma sus dos jugadores.",
    "WE_UNAVAILABLE": {
      "no_ball_events": "No disponibles: sin eventos de pelota.",
      "no_ball_presence": "No disponibles: no se sabe en qué momentos se ve la pelota.",
      "no_sides": "No disponibles: no se indicó qué pareja ocupa cada mitad de la pista."
    },
    "WE_SCHEMA_10": "No disponibles: el informe es de una versión anterior a los winners y errores.",
    "SCOPE_PLAY": "Cifras de sólo juego: cuenta lo que pasa dentro de los puntos.",
    "SCOPE_WHOLE": "Cifras del partido entero: incluyen las pausas entre puntos.",
    "MIXED": "Las dos parejas salen mezcladas durante el {mixed_pct} % del tiempo: los datos de los cuatro jugadores son poco fiables y no se dan cifras de pareja.",
    "LOW": "No se sabe dónde está {nombre} durante el {no_position_pct} % del tiempo: sus datos y los de la pareja {pareja} son poco fiables.",
    "BALL_WHOLE": "Golpes y rallies cuentan todo el vídeo, no sólo los puntos.",
    "WINNERS_NOT_MARKS": "Los puntos detectados, los winners y los errores salen de la detección automática, no de las marcas del usuario: el número de puntos puede no coincidir.",
    "OLD_REPORT": "Este informe es de una versión anterior: no trae {lista}. Vuelve a generarlo.",
    "SUMMARY_TITLE": "Resumen",
    "SUMMARY_PLAY": "En los puntos",
    "SUMMARY_WHOLE": "En todo el partido, pausas incluidas",
    "DISTANCE_ONE": "{ambito}, quien más distancia ha recorrido es {nombre}: {metros} m.",
    "DISTANCE_SOME": "{ambito}, quienes más distancia han recorrido son {lista}, con una distancia parecida.",
    "DISTANCE_ALL": "{ambito}, los cuatro han recorrido una distancia parecida: {lista}.",
    "DISTANCE_ITEM": "{nombre} ({metros} m)",
    "ATTACK_ONE": "{ambito}, la pareja que más ha atacado es {pareja}: {pct} % del tiempo.",
    "ATTACK_SIMILAR": "{ambito}, las dos parejas han atacado parecido: {pareja1}, {pct1} % del tiempo, y {pareja2}, {pct2} %.",
    "NO_DISTANCE": "No se puede saber quién ha recorrido más distancia: {motivo}.",
    "NO_ATTACK": "No se puede saber qué pareja ha atacado más: {motivo}.",
    "NO_SUMMARY": "No se puede saber quién ha recorrido más distancia ni qué pareja ha atacado más: {motivo}.",
    "WHY_OLD": "este informe es de una versión anterior y no dice si sus datos son fiables",
    "WHY_MIXED": "las dos parejas salen mezcladas",
    "WHY_NO_DISTANCE": "falta la distancia de {lista}",
    "WHY_NO_ATTACK": "falta el dato de ataque de {lista}",
    "WHY_UNRELIABLE": "los datos de {lista} son poco fiables",
    "SIMILAR_DISTANCE": 0.05,
    "SIMILAR_ATTACK": 5.0,
    "ROUNDING": 1e-9,
    "OLD_LISTS": {"1.0": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego, los winners y errores ni la táctica", "1.1": "los nombres, las cifras de sólo juego, la fiabilidad, el mapa de juego ni la táctica", "1.2": "los nombres, las cifras de sólo juego, la fiabilidad ni la táctica", "1.3": "la táctica (distancia a la red y separación de la pareja a lo ancho)"},
    "BASIC_VERSIONS": ["1.0", "1.1", "1.2"],
    "UNRELIABLE": "Poco fiable",
    "NOT_RELIABLE": "No fiable",
    "NO_DATA": "Sin dato",
    "PCT_DECIMALS": 1,
    "NO_DATA_PHRASES": {"player_absent": "no se le ha localizado en ningún momento", "no_points": "no hay ningún punto", "no_play_position": "no se le ha localizado dentro de los puntos", "no_time": "no se le ha localizado el tiempo suficiente", "no_moving_samples": "no se le ha visto en movimiento el tiempo suficiente", "no_shot_speed": "ningún golpe suyo permite estimar la velocidad", "no_ball_events": "no hay datos de la pelota"},
    "TEAM_NO_DATA_PHRASES": {"player_absent": "a uno de los dos no se le ha localizado en ningún momento", "no_points": "no hay ningún punto", "no_play_position": "a uno de los dos no se le ha localizado dentro de los puntos", "no_time": "no se le ha localizado el tiempo suficiente", "no_moving_samples": "no se le ha visto en movimiento el tiempo suficiente", "no_shot_speed": "ningún golpe suyo permite estimar la velocidad", "no_ball_events": "no hay datos de la pelota", "no_common_frames": "los dos nunca están localizados a la vez", "no_pair_data": "los dos nunca están localizados a la vez", "no_pair_velocity": "los dos nunca están localizados a la vez el tiempo suficiente"},
    "MAIN_PLAYER_HEADER": ["Jugador", "Distancia (m)", "Vel. media en el suelo (m/s)", "Vel. máx. en el suelo (m/s)", "Red (%)", "Transición (%)", "Fondo (%)"],
    "MAIN_TEAM_HEADER": ["Pareja", "Separación media (m)", "Cobertura aprox. (m²)", "Ataque (%)", "Mixto (%)", "Defensa (%)", "Transiciones"],
    "PLAYERS_NOTE": "Distancia y velocidades en el suelo, estimadas. Red, transición y fondo: % del tiempo localizado en cada zona.",
    "TEAMS_NOTE": "Cobertura aproximada: la zona que ha cubierto la pareja; suele salir algo mayor que la real. Ataque, mixto y defensa: % del tiempo con los dos localizados.",
    "SHOTS_NOTE": "Velocidad de la pelota: horizontal media estimada entre el golpe y el evento siguiente (bote, pared o golpe); no es velocidad de salida ni 3D.",
    "BLIND_SPOTS": "No se ven un reparto de tres contra uno, dos compañeros cambiados entre sí ni las dos parejas enteras cambiadas: en esos casos los nombres saldrían cambiados sin aviso.",
    "TACTICS_TITLE": "Táctica",
    "TACTICS_PLAYER_HEADER": ["Jugador", "Demasiado cerca de la red (%)", "Zona ideal (%)", "Lejos de la red (%)"],
    "TACTICS_TEAM_HEADER": ["Pareja", "Separación a lo ancho, media (m)", "Demasiado juntos (%)", "En cuerda (%)", "Demasiado separados (%)", "Se mueven a la vez al mismo lado (%)"],
    "TACTICS_PLAYERS_NOTE": "% del tiempo localizado según la distancia a la red: demasiado cerca, a menos de {near_m} m; zona ideal, de {near_m} a {far_m} m; lejos, a más de {far_m} m. Son reglas orientativas de entrenador, no una nota. No son las zonas red, transición y fondo de «Jugadores», que cambian a 4 y 7 m de la red.",
    "TACTICS_TEAMS_NOTE": "La cuerda: los dos compañeros se mueven como si fueran atados. Separación a lo ancho de la pista, con los dos localizados: demasiado juntos, a menos de {rope_min_m} m; en cuerda, de {rope_min_m} a {rope_max_m} m; demasiado separados, a más de {rope_max_m} m. La «Separación media» de «Parejas» es en cualquier dirección. Se mueven a la vez al mismo lado: % estimado del tiempo en que los dos van de lado hacia el mismo sitio a {joint_speed} m/s o más. Son reglas orientativas de entrenador.",
    "TACTICS_WINDOW_NOTE": "Velocidad a lo ancho: recta en una ventana de {vel_window_s} s.",
    "TACTICS_PLAYER_KEYS": [[["pct", "too_close"], "tactics_pct"], [["pct", "ideal"], "tactics_pct"], [["pct", "back"], "tactics_pct"]],
    "TACTICS_TEAM_KEYS": [[["rope", "mean_sep_m"], "tactics_sep_m"], [["rope", "pct", "narrow"], "tactics_pct"], [["rope", "pct", "on_rope"], "tactics_pct"], [["rope", "pct", "wide"], "tactics_pct"], [["joint", "pct"], "tactics_pct"]],
    "DETAILS_TITLE": "Detalles técnicos"
  };
  // </md-constants>

  // Mapa de calor (T-284, T-305, ADR-036): textos, colores y líneas de la pista de la vista gráfica. Los lee `tests/test_report_player_static.py`.
  // <map-constants>
  const MAP = {
    "TITLE": "Mapa de calor",
    "SCOPE": "Segundos en cada celda (misma escala para los cuatro):",
    "SHORT_HALVES": "Las dos mitades de la pista van juntas en la de abajo.",
    "SHORT_ESTIMATED": "Distancia y velocidades en el suelo, estimadas.",
    "HELP_TITLE": "Cómo se leen los mapas y las cifras",
    "HELP": "Menos tiempo, color más claro; más tiempo, color más oscuro. El doble de oscuro no es el doble de tiempo: mira los segundos de la leyenda. La escala es común a los cuatro jugadores. Celda sin color de la mitad de abajo: 0 s. Cada celda enseña sus segundos al pasar el puntero.",
    "GRID_DECIMALS": 2,
    "COLOR_LOW": [255, 237, 160],
    "COLOR_HIGH": [128, 0, 38],
    "LEGEND_STEPS": 5,
    "LEGEND_MIN_GAP": 0.18,
    "EMPTY": "Escala: ninguna celda tiene tiempo; no hay nada que pintar.",
    "NOTE": "Lo jugado en las dos mitades de la pista va junto en la mitad de abajo, con la mitad lejana girada 180° (la derecha del jugador sigue siendo su derecha). La mitad de arriba sólo lleva las líneas: que esté vacía no significa 0 s. Sólo cuenta el tiempo de juego, el de dentro de los puntos.",
    "COURT": {
      "WIDTH": 10,
      "LENGTH": 20,
      "LINES": [
        [[0, 0], [10, 0]],
        [[10, 0], [10, 20]],
        [[10, 20], [0, 20]],
        [[0, 20], [0, 0]],
        [[0, 10], [10, 10]],
        [[0, 3.05], [10, 3.05]],
        [[0, 16.95], [10, 16.95]],
        [[5, 3.05], [5, 16.95]]
      ]
    }
  };
  // </map-constants>

  const ZONES = ["net", "transition", "defense"];
  const POSITIONS = ["attack", "mixed", "defense"];
  const PIDS = ["P1", "P2", "P3", "P4"];
  const TIDS = ["T1", "T2"];
  const TEAM_MEMBERS = { T1: ["P1", "P2"], T2: ["P3", "P4"] };
  const RALLY_HEADER = ["#", "Inicio (s)", "Fin (s)", "Golpes"];
  const VERSION_RE = /^1\.(0|[1-9][0-9]*)$/;
  const MAX_ABS = 1e21;

  // ------------------------------------------------------------------------------------------------------------
  // Formato: igual que `f"{v:.{d}f}".replace(".", ",")` de Python (mitad al par en empates exactos)
  // ------------------------------------------------------------------------------------------------------------

  function incrementDecimalString(digits) {
    const out = digits.split("");
    let i = out.length - 1;
    while (i >= 0) {
      if (out[i] === "9") {
        out[i] = "0";
        i -= 1;
      } else {
        out[i] = String(Number(out[i]) + 1);
        return out.join("");
      }
    }
    return "1" + out.join("");
  }

  function formatNumber(v, d) {
    if (v === null || v === undefined) {
      return MD.DASH;
    }
    const negative = v < 0 || Object.is(v, -0);
    const s = Math.abs(v).toFixed(100);
    const dot = s.indexOf(".");
    const ent = s.slice(0, dot);
    const frac = s.slice(dot + 1);
    let digits = ent + frac.slice(0, d);
    const rest = frac.slice(d);
    let up = false;
    if (rest.charAt(0) > "5") {
      up = true;
    } else if (rest.charAt(0) === "5") {
      if (/[1-9]/.test(rest.slice(1))) {
        up = true;
      } else {
        up = (Number(digits.charAt(digits.length - 1)) % 2) === 1;
      }
    }
    if (up) {
      digits = incrementDecimalString(digits);
    }
    let text = digits;
    if (d > 0) {
      text = digits.slice(0, digits.length - d) + "," + digits.slice(digits.length - d);
    }
    return (negative ? "-" : "") + text;
  }

  function fmt(v, key) {
    return formatNumber(v, MD.DECIMALS[key]);
  }

  // ------------------------------------------------------------------------------------------------------------
  // Validación de lo que se lee (no reimplementa el esquema completo: la fuente de verdad es validate_report)
  // ------------------------------------------------------------------------------------------------------------

  class ReportError extends Error {}

  function typeName(t) {
    return { object: "objeto", array: "array", string: "cadena", number: "número", integer: "entero",
      boolean: "booleano" }[t] || t;
  }

  function isObject(x) {
    return x !== null && typeof x === "object" && !Array.isArray(x);
  }

  function matches(x, t) {
    switch (t) {
      case "object": return isObject(x);
      case "array": return Array.isArray(x);
      case "string": return typeof x === "string";
      case "boolean": return typeof x === "boolean";
      case "number": return typeof x === "number" && Number.isFinite(x);
      case "integer": return typeof x === "number" && Number.isInteger(x);
      default: return false;
    }
  }

  // Devuelve node[key] tras comprobar presencia y tipo; `type` admite "…|null".
  function need(node, ptr, key, type) {
    const p = ptr + "/" + key;
    if (!Object.prototype.hasOwnProperty.call(node, key)) {
      throw new ReportError("Falta la sección obligatoria " + p + ".");
    }
    const v = node[key];
    const nullable = type.endsWith("|null");
    const base = nullable ? type.slice(0, -5) : type;
    if (v === null && nullable) {
      return v;
    }
    if (!matches(v, base)) {
      throw new ReportError("Tipo no válido en " + p + ": se esperaba " + typeName(base) +
        (nullable ? " o null" : "") + ".");
    }
    if ((base === "number" || base === "integer") && Math.abs(v) >= MAX_ABS) {
      throw new ReportError("Valor fuera de rango en " + p + ".");
    }
    return v;
  }

  function validate(report) {
    if (!isObject(report)) {
      throw new ReportError("El informe debe ser un objeto JSON.");
    }
    const sv = report.schema_version;
    if (typeof sv !== "string" || !VERSION_RE.test(sv)) {
      const shown = sv === undefined ? "(ausente)" : (typeof sv === "string" ? sv : JSON.stringify(sv));
      throw new ReportError("Versión de esquema no soportada: «" + shown + "» (se espera 1.x).");
    }
    const kind = need(report, "", "kind", "string");
    if (kind !== "padel.match_report") {
      throw new ReportError("No es un informe de partido (kind).");
    }
    const meta = need(report, "", "meta", "object");
    need(meta, "/meta", "n_frames", "integer");
    need(meta, "/meta", "duration_s", "number");
    need(meta, "/meta", "fps", "number");
    const params = need(meta, "/meta", "params", "object");
    need(need(params, "/meta/params", "movement", "object"), "/meta/params/movement", "gate_speed", "number");
    need(need(params, "/meta/params", "partners", "object"), "/meta/params/partners", "area_bias", "string");
    need(need(params, "/meta/params", "positioning", "object"), "/meta/params/positioning", "min_dwell_s",
      "number");
    const occp = need(params, "/meta/params", "occupancy", "object");
    const nx = need(occp, "/meta/params/occupancy", "nx", "integer");
    const ny = need(occp, "/meta/params/occupancy", "ny", "integer");
    if (nx < 1) {
      throw new ReportError("Valor fuera de rango en /meta/params/occupancy/nx.");
    }
    if (ny < 1) {
      throw new ReportError("Valor fuera de rango en /meta/params/occupancy/ny.");
    }

    const players = need(report, "", "players", "object");
    const noOccupancy = [];
    for (const pid of ["P1", "P2", "P3", "P4"]) {
      const pp = "/players/" + pid;
      const p = need(players, "/players", pid, "object");
      need(p, pp, "team", "string");
      const mv = need(p, pp, "movement", "object|null");
      if (mv !== null) {
        need(mv, pp + "/movement", "distance_m", "number");
        need(mv, pp + "/movement", "mean_speed", "number|null");
        need(mv, pp + "/movement", "max_speed", "number|null");
      }
      const zp = need(p, pp, "zone_pct", "object|null");
      if (zp !== null) {
        for (const z of ["net", "transition", "defense"]) {
          need(zp, pp + "/zone_pct", z, "number|null");
        }
      }
      const sh = need(p, pp, "shots", "object|null");
      if (sh !== null) {
        need(sh, pp + "/shots", "n_shots", "integer");
        need(sh, pp + "/shots", "n_with_speed", "integer");
        need(sh, pp + "/shots", "mean_speed_kmh", "number|null");
        need(sh, pp + "/shots", "max_speed_kmh", "number|null");
      }
      const occ = need(p, pp, "occupancy", "object|null");
      if (occ === null) {
        noOccupancy.push(pid);
      } else {
        validateOccupancy(occ, pp + "/occupancy", nx, ny);
      }
    }

    const teams = need(report, "", "teams", "object");
    for (const tid of ["T1", "T2"]) {
      const tp = "/teams/" + tid;
      const t = need(teams, "/teams", tid, "object");
      const names = need(t, tp, "players", "array");
      names.forEach(function (n, i) {
        if (typeof n !== "string") {
          throw new ReportError("Tipo no válido en " + tp + "/players/" + i + ": se esperaba cadena.");
        }
      });
      const pa = need(t, tp, "partners", "object|null");
      if (pa !== null) {
        const sep = need(pa, tp + "/partners", "separation", "object");
        need(sep, tp + "/partners/separation", "mean_m", "number|null");
        need(pa, tp + "/partners", "area_m2", "number");
      }
      const po = need(t, tp, "positioning", "object|null");
      if (po !== null) {
        const pct = need(po, tp + "/positioning", "pct", "object");
        for (const s of ["attack", "mixed", "defense"]) {
          need(pct, tp + "/positioning/pct", s, "number|null");
        }
        need(po, tp + "/positioning", "transitions", "array");
      }
    }

    const ball = need(report, "", "ball", "object");
    const shots = need(ball, "/ball", "shots", "object|null");
    if (shots !== null) {
      need(shots, "/ball/shots", "n_hits", "integer");
      need(shots, "/ball/shots", "n_unassigned", "integer");
    }
    const rallies = need(ball, "/ball", "rallies", "object|null");
    if (rallies !== null) {
      const list = need(rallies, "/ball/rallies", "rallies", "array");
      list.forEach(function (r, i) {
        const rp = "/ball/rallies/rallies/" + i;
        if (!isObject(r)) {
          throw new ReportError("Tipo no válido en " + rp + ": se esperaba objeto.");
        }
        need(r, rp, "start", "number");
        need(r, rp, "end", "number");
        need(r, rp, "n_hits", "integer");
      });
    }
    const missing = need(report, "", "missing", "array");

    // Tiempos por zona (T-284): un jugador sin `occupancy` lleva su motivo en `missing` y el motivo tiene frase.
    noOccupancy.forEach(function (pid) {
      needPlayReason(missing, "/players/" + pid + "/occupancy");
    });

    // Mapa de juego (T-305): desde el esquema 1.2 es obligatorio.
    if (!isWithoutPlay(sv)) {
      validatePlay(report, missing);
    }

    // Nombres, cifras de sólo juego y fiabilidad (T-308): desde el esquema 1.3.
    if (!isOld(report)) {
      validateNamesAndReliability(report, missing);
    }

    // Táctica (T-321): desde el esquema 1.4.
    if (hasTactics(report)) {
      validateTactics(report, missing);
    }

    // Winners y errores (T-276): el esquema 1.0 no los tiene; en 1.x se lee sólo lo que se enseña.
    if (sv !== "1.0") {
      const points = need(report, "", "points", "object|null");
      if (points === null) {
        validatePointsMissing(missing);
      } else {
        need(points, "/points", "n_points", "integer");
        need(points, "/points", "n_attributed", "integer");
        const un = need(points, "/points", "unattributed", "object");
        const known = MD.UNATTRIBUTED_LABELS.map(function (pair) { return pair[0]; });
        Object.keys(un).forEach(function (k) {
          if (known.indexOf(k) < 0) {
            throw new ReportError("Motivo de punto sin atribuir desconocido: /points/unattributed/" + k + ".");
          }
        });
        known.forEach(function (k) { need(un, "/points/unattributed", k, "integer"); });
      }
      for (const pid of ["P1", "P2", "P3", "P4"]) {
        validateWinnersErrors(report.players[pid], "/players/" + pid);
      }
      for (const tid of ["T1", "T2"]) {
        validateWinnersErrors(report.teams[tid], "/teams/" + tid);
      }
    }
  }

  // `occupancy` de un jugador: tiempos por mitad y zona y la rejilla `ny` x `nx` de segundos (>= 0).
  function validateOccupancy(occ, ptr, nx, ny) {
    const zs = need(occ, ptr, "zones_s", "object");
    for (const s of ["near", "far"]) {
      const side = need(zs, ptr + "/zones_s", s, "object");
      for (const z of ZONES) {
        need(side, ptr + "/zones_s/" + s, z, "number");
      }
    }
    validateGrid(occ, ptr, nx, ny);
  }

  function validateGrid(node, ptr, nx, ny) {
    const gp = ptr + "/grid_s";
    const grid = need(node, ptr, "grid_s", "array");
    const shape = "La rejilla " + gp + " no mide ny × nx (" + String(ny) + " × " + String(nx) + ").";
    if (grid.length !== ny) {
      throw new ReportError(shape);
    }
    grid.forEach(function (row, iy) {
      if (!Array.isArray(row) || row.length !== nx) {
        throw new ReportError(shape);
      }
      row.forEach(function (v, ix) {
        if (typeof v !== "number" || !Number.isFinite(v) || v < 0 || v >= MAX_ABS) {
          throw new ReportError("Valor no válido en " + gp + "/" + String(iy) + "/" + String(ix) +
            ": se esperaba un número ≥ 0 (segundos).");
        }
      });
    });
  }

  function isWithoutPlay(sv) {
    return sv === "1.0" || sv === "1.1";
  }

  // Un nodo null de juego (o de `occupancy`) lleva su motivo en `missing` y el motivo tiene frase.
  function needPlayReason(missing, path) {
    const reason = missingReason(missing, path);
    if (reason === null) {
      throw new ReportError("Falta el motivo de " + path + " en missing.");
    }
    if (!Object.prototype.hasOwnProperty.call(MD.PLAY_UNAVAILABLE, reason)) {
      throw new ReportError("Motivo de " + path + " sin frase: " + reason + ".");
    }
    return reason;
  }

  // Número >= 0 (o null con motivo, si `missing` se da).
  function needSeconds(node, ptr, key, missing, type) {
    const v = need(node, ptr, key, (type || "number") + (missing ? "|null" : ""));
    if (v === null) {
      needPlayReason(missing, ptr + "/" + key);
    } else if (v < 0) {
      throw new ReportError("Valor fuera de rango en " + ptr + "/" + key + ".");
    }
    return v;
  }

  function validatePlay(report, missing) {
    const pp = "/meta/params/play";
    const prm = need(report.meta.params, "/meta/params", "play", "object");
    const cell = need(prm, pp, "cell_m", "number");
    const nx = need(prm, pp, "nx", "integer");
    const ny = need(prm, pp, "ny", "integer");
    // La rejilla tiene que cubrir justo media pista: si no, las líneas quedarían descolocadas respecto al calor.
    if (nx < 1 || ny < 1 || Math.abs(nx * cell - MAP.COURT.WIDTH) > 1e-9 ||
        Math.abs(ny * cell - MAP.COURT.LENGTH / 2) > 1e-9) {
      throw new ReportError("La rejilla de " + pp + " no cubre media pista (" + String(MAP.COURT.WIDTH) + " × " +
        String(MAP.COURT.LENGTH / 2) + " m).");
    }
    const play = need(report, "", "play", "object");
    const source = need(play, "/play", "source", "string");
    if (!Object.prototype.hasOwnProperty.call(MD.PLAY_SOURCE_LABELS, source)) {
      throw new ReportError("Fuente desconocida en /play/source: " + source + ".");
    }
    needSeconds(play, "/play", "n_points", missing, "integer");
    needSeconds(play, "/play", "inside_s", missing);
    needSeconds(play, "/play", "outside_s", missing);
    for (const pid of ["P1", "P2", "P3", "P4"]) {
      const base = "/players/" + pid;
      const pl = need(report.players[pid], base, "play", "object|null");
      if (pl === null) {
        needPlayReason(missing, base + "/play");
        continue;
      }
      needSeconds(pl, base + "/play", "inside_s");
      needSeconds(pl, base + "/play", "outside_s");
      const map = need(pl, base + "/play", "map", "object|null");
      if (map === null) {
        needPlayReason(missing, base + "/play/map");
        continue;
      }
      validateGrid(map, base + "/play/map", nx, ny);
      const zones = need(map, base + "/play/map", "zones_s", "object");
      for (const z of ZONES) {
        needSeconds(zones, base + "/play/map/zones_s", z);
      }
    }
  }

  // Anterior a 1.3: sin nombres, cifras de juego, fiabilidad ni resumen.
  function isOld(report) {
    return MD.BASIC_VERSIONS.indexOf(report.schema_version) >= 0;
  }

  // Desde 1.4 no le falta nada que se recupere volviendo a generarlo (T-321).
  function hasTactics(report) {
    return !Object.prototype.hasOwnProperty.call(MD.OLD_LISTS, report.schema_version);
  }

  // Un null de la táctica lleva su motivo en `missing` y el motivo tiene frase.
  function needPhrase(missing, path, phrases) {
    const reason = missingReason(missing, path);
    if (reason === null) {
      throw new ReportError("Falta el motivo de " + path + " en missing.");
    }
    if (!Object.prototype.hasOwnProperty.call(phrases, reason)) {
      throw new ReportError("Motivo de " + path + " sin frase: " + reason + ".");
    }
  }

  // Táctica de un jugador o una pareja (`node[key]`): las cifras de `keys`, cada una número o null con motivo.
  function validateTacticsNode(node, ptr, keys, missing, phrases) {
    const tactics = need(node, ptr, "tactics", "object|null");
    const base = ptr + "/tactics";
    if (tactics === null) {
      needPhrase(missing, base, phrases);
      return;
    }
    keys.forEach(function (entry) {
      let at = tactics;
      let path = base;
      entry[0].slice(0, -1).forEach(function (k) {
        at = need(at, path, k, "object");
        path += "/" + k;
      });
      const last = entry[0][entry[0].length - 1];
      if (need(at, path, last, "number|null") === null) {
        needPhrase(missing, path + "/" + last, phrases);
      }
    });
  }

  function validateTactics(report, missing) {
    const pp = "/meta/params/tactics";
    const prm = need(report.meta.params, "/meta/params", "tactics", "object");
    for (const k of ["near_m", "far_m", "rope_min_m", "rope_max_m", "joint_speed", "vel_window_s"]) {
      need(prm, pp, k, "number");
    }
    const check = function (group, id, keys, phrases) {
      const node = report[group][id];
      const ptr = "/" + group + "/" + id;
      validateTacticsNode(node, ptr, keys, missing, phrases);
      if (node.play !== null) {
        validateTacticsNode(node.play, ptr + "/play", keys, missing, phrases);
      }
    };
    PIDS.forEach(function (pid) { check("players", pid, MD.TACTICS_PLAYER_KEYS, MD.NO_DATA_PHRASES); });
    TIDS.forEach(function (tid) { check("teams", tid, MD.TACTICS_TEAM_KEYS, MD.TEAM_NO_DATA_PHRASES); });
  }

  function validateNames(names) {
    const seen = [];
    for (const pid of PIDS) {
      const name = need(names, "/names", pid, "string");
      if (name === "" || name !== name.trim() || /[\u0000-\u001f\u007f-\u009f|]/.test(name) ||
          /\p{Cs}/u.test(name) || seen.indexOf(name) >= 0) {
        throw new ReportError("Nombre no válido en /names/" + pid + ".");
      }
      seen.push(name);
    }
  }

  function validateFigures(node, ptr, partners) {
    if (partners) {
      const pa = need(node, ptr, "partners", "object|null");
      if (pa !== null) {
        const sep = need(pa, ptr + "/partners", "separation", "object");
        need(sep, ptr + "/partners/separation", "mean_m", "number|null");
        need(pa, ptr + "/partners", "area_m2", "number|null");
      }
      const po = need(node, ptr, "positioning", "object|null");
      if (po !== null) {
        const pct = need(po, ptr + "/positioning", "pct", "object");
        for (const s of ["attack", "mixed", "defense"]) {
          need(pct, ptr + "/positioning/pct", s, "number|null");
        }
        need(po, ptr + "/positioning", "transitions", "array|null");
      }
      return;
    }
    const mv = need(node, ptr, "movement", "object|null");
    if (mv !== null) {
      for (const k of ["distance_m", "mean_speed", "max_speed"]) {
        need(mv, ptr + "/movement", k, "number|null");
      }
    }
    const zp = need(node, ptr, "zone_pct", "object|null");
    if (zp !== null) {
      for (const z of ZONES) {
        need(zp, ptr + "/zone_pct", z, "number|null");
      }
    }
  }

  function validateNamesAndReliability(report, missing) {
    const names = need(report, "", "names", "object|null");
    if (names !== null) {
      validateNames(names);
    }
    const pp = "/meta/params/reliability";
    const prm = need(report.meta.params, "/meta/params", "reliability", "object");
    for (const k of ["mixed_run_s", "mixed_pct", "no_position_pct"]) {
      need(prm, pp, k, "number");
    }
    const rel = need(report, "", "reliability", "object");
    for (const scope of ["match", "play"]) {
      const block = need(rel, "/reliability", scope, scope === "play" ? "object|null" : "object");
      if (block === null) {
        needPlayReason(missing, "/reliability/" + scope);
        continue;
      }
      const bp = "/reliability/" + scope;
      need(block, bp, "mixed", "boolean");
      need(block, bp, "mixed_pct", "number|null");
      const players = need(block, bp, "players", "object");
      for (const pid of PIDS) {
        const p = need(players, bp + "/players", pid, "object");
        need(p, bp + "/players/" + pid, "low", "boolean");
        need(p, bp + "/players/" + pid, "no_position_pct", "number");
      }
    }
    for (const pid of PIDS) {
      const play = report.players[pid].play;
      if (play !== null) {
        validateFigures(play, "/players/" + pid + "/play", false);
      }
    }
    for (const tid of TIDS) {
      const play = need(report.teams[tid], "/teams/" + tid, "play", "object|null");
      if (play !== null) {
        validateFigures(play, "/teams/" + tid + "/play", true);
      }
    }
  }

  function validateWinnersErrors(node, ptr) {
    const we = need(node, ptr, "winners_errors", "object|null");
    if (we !== null) {
      need(we, ptr + "/winners_errors", "winners", "integer");
      need(we, ptr + "/winners_errors", "errors", "integer");
    }
  }

  // Con un nodo null, el motivo está en `missing` (entrada con ese `path`) y debe tener frase.
  function missingReason(missing, path) {
    let reason = null;
    missing.forEach(function (e, i) {
      if (!isObject(e)) {
        throw new ReportError("Tipo no válido en /missing/" + i + ": se esperaba objeto.");
      }
      if (e.path === path) {
        if (typeof e.reason !== "string") {
          throw new ReportError("Tipo no válido en /missing/" + i + "/reason: se esperaba cadena.");
        }
        reason = e.reason;
      }
    });
    return reason;
  }

  function validatePointsMissing(missing) {
    const reason = missingReason(missing, "/points");
    if (reason === null) {
      throw new ReportError("Falta el motivo de /points en missing.");
    }
    if (!Object.prototype.hasOwnProperty.call(MD.WE_UNAVAILABLE, reason)) {
      throw new ReportError("Motivo de /points sin frase: " + reason + ".");
    }
  }

  // ------------------------------------------------------------------------------------------------------------
  // Render (se construye en un fragmento y sólo al final sustituye el contenido de #report)
  // ------------------------------------------------------------------------------------------------------------

  function el(tag, text, id) {
    const e = document.createElement(tag);
    if (text !== undefined && text !== null) {
      e.textContent = text;
    }
    if (id) {
      e.id = id;
    }
    return e;
  }

  // Una cifra no se parte en dos líneas (`.num`); acotada en largo para que no desborde si es un nombre.
  function keepWhole(e, text) {
    if (/^-?\d{1,9}(,\d{1,3})?$/.test(text)) {
      e.className = "num";
    }
    return e;
  }

  function buildTable(id, header, rows) {
    const table = el("table", null, id);
    const thead = el("thead");
    const htr = el("tr");
    header.forEach(function (h) { htr.appendChild(el("th", h)); });
    thead.appendChild(htr);
    const tbody = el("tbody");
    rows.forEach(function (r) {
      const tr = el("tr");
      r.forEach(function (c, i) {
        const td = keepWhole(el("td", c), c);
        td.dataset.label = header[i];
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(thead);
    table.appendChild(tbody);
    return table;
  }

  function dig(node) {
    // Valor anidado; null si un nodo intermedio es null (como `_get` de report_md).
    let d = node;
    for (let i = 1; i < arguments.length; i += 1) {
      if (d === null) {
        return null;
      }
      d = d[arguments[i]];
    }
    return d;
  }

  // ------------------------------------------------------------------------------------------------------------
  // Qué se enseña (T-308): mismas reglas que `report_view.py`; un test compara sus textos con el Markdown
  // ------------------------------------------------------------------------------------------------------------

  function viewOf(report) {
    const old = isOld(report);
    const scope = !old && report.play.n_points ? "play" : "whole";
    const names = old ? null : report.names;
    const labels = {};
    PIDS.forEach(function (pid) { labels[pid] = names === null ? pid : names[pid]; });
    TIDS.forEach(function (tid) {
      const members = report.teams[tid].players.length > 0 ? report.teams[tid].players : TEAM_MEMBERS[tid];
      labels[tid] = names === null ? tid : members.map(function (p) { return labels[p]; }).join(" y ");
    });
    const warnings = [];
    if (!hasTactics(report)) {
      warnings.push(MD.OLD_REPORT.replace("{lista}", function () { return MD.OLD_LISTS[report.schema_version]; }));
    }
    if (scope === "play") {
      warnings.push(MD.SCOPE_PLAY);
      if (report.play.source !== "marks") {
        warnings.push(MD.PLAY_AUTO);
      }
    } else {
      warnings.push(MD.SCOPE_WHOLE);
    }
    const block = old ? null : report.reliability[scope === "play" ? "play" : "match"];
    const marked = new Set();
    let mixed = false;
    if (block !== null) {
      mixed = block.mixed;
      if (mixed) {
        warnings.push(MD.MIXED.replace("{mixed_pct}", formatNumber(block.mixed_pct, MD.PCT_DECIMALS)));
        PIDS.concat(TIDS).forEach(function (k) { marked.add(k); });
      }
      TIDS.forEach(function (tid) {
        TEAM_MEMBERS[tid].forEach(function (pid) {
          if (block.players[pid].low) {
            marked.add(pid);
            marked.add(tid);
          }
        });
      });
      TIDS.forEach(function (tid) {
        TEAM_MEMBERS[tid].forEach(function (pid) {
          if (block.players[pid].low) {
            const fields = {
              nombre: labels[pid],
              no_position_pct: formatNumber(block.players[pid].no_position_pct, MD.PCT_DECIMALS),
              pareja: labels[tid]
            };
            // Una sola pasada: lo que traiga un nombre no se vuelve a sustituir
            warnings.push(MD.LOW.replace(/\{(nombre|no_position_pct|pareja)\}/g,
              function (m, k) { return fields[k]; }));
          }
        });
      });
    }
    const play = scope === "play";
    const ballNote = play && report.ball.shots !== null ? MD.BALL_WHOLE : null;
    const winnersNote = play && report.play.source === "marks" && report.points !== null ?
      MD.WINNERS_NOT_MARKS : null;
    return { old: old, scope: scope, labels: labels, warnings: warnings, marked: marked, mixed: mixed,
      ballNote: ballNote, winnersNote: winnersNote };  // lo mismo que `report_view.view`
  }

  function tag(view, key) {
    return view.labels[key] + (view.marked.has(key) ? " (" + MD.UNRELIABLE + ")" : "");
  }

  // Valor en `path`; si un nodo del camino es null, su motivo según `missing`.
  function lookup(report, path) {
    let node = report;
    for (let i = 0; i < path.length; i += 1) {
      node = node[path[i]];
      const ptr = "/" + path.slice(0, i + 1).join("/");
      if (node === undefined) {
        throw new ReportError("Falta la sección obligatoria " + ptr + ".");
      }
      if (node === null) {
        const reason = missingReason(report.missing, ptr);
        if (reason === null) {
          throw new ReportError("Falta el motivo de " + ptr + " en missing.");
        }
        return { value: null, reason: reason, path: ptr };
      }
    }
    return { value: node, reason: null };
  }

  // Como `report_view.transition_count`: sin ningún % de estado con dato no hay «0» transiciones, no hay dato.
  function transitionCount(report, positioning) {
    const got = lookup(report, positioning.concat(["transitions"]));
    if (got.reason !== null) {
      return got;
    }
    const pct = POSITIONS.map(function (s) { return lookup(report, positioning.concat(["pct", s])); });
    if (pct.every(function (p) { return p.value === null; })) {
      return pct[0];
    }
    return { value: got.value.length, reason: null };
  }

  // Celdas de la parte principal: «Sin dato» y, aparte, una línea por jugador o pareja y motivo.
  function missingNotes(view, phrases) {
    const out = [];
    return {
      lines: out,
      note: function (who, reason, path) {
        if (!Object.prototype.hasOwnProperty.call(phrases, reason)) {
          throw new ReportError("Motivo de " + path + " sin frase: " + reason + ".");
        }
        const line = MD.NO_DATA + " de " + view.labels[who] + ": " + phrases[reason] + ".";
        if (out.indexOf(line) < 0) {
          out.push(line);
        }
        return MD.NO_DATA;
      },
      cell: function (report, who, path, key) {
        const got = lookup(report, path);
        if (got.reason !== null) {
          return this.note(who, got.reason, got.path);
        }
        return key === null ? String(got.value) : fmt(got.value, key);
      }
    };
  }

  function appendLines(parent, id, texts) {
    if (texts.length === 0) {
      return;
    }
    const box = el("div", null, id);
    texts.forEach(function (t) { box.appendChild(el("p", t)); });
    parent.appendChild(box);
  }

  // ------------------------------------------------------------------------------------------------------------
  // Resumen de arriba (T-310): las reglas de `report_view.summary`. Sólo compara las cifras del informe para elegir la
  // frase; no enseña ninguna que no esté en él.
  // ------------------------------------------------------------------------------------------------------------

  // Rellena una plantilla en una sola pasada: lo que traiga un nombre no se vuelve a sustituir.
  function fill(template, fields) {
    return template.replace(/\{(\w+)\}/g, function (m, k) { return fields[k]; });
  }

  // «A», «A y B», «A, B y C».
  function listed(items) {
    return items.length === 1 ? items[0] : items.slice(0, -1).join(", ") + " y " + items[items.length - 1];
  }

  // Valores de los comparados, o el motivo por el que no se pueden comparar: primero lo que falta, luego lo marcado.
  function compared(report, view, keys, pathOf, whyMissing) {
    const values = keys.map(function (k) { return lookup(report, pathOf(k)).value; });
    const label = function (k) { return view.labels[k]; };
    const missing = keys.filter(function (k, i) { return values[i] === null; });
    if (missing.length > 0) {
      return { values: null, why: fill(whyMissing, { lista: listed(missing.map(label)) }), marked: false };
    }
    const marked = keys.filter(function (k) { return view.marked.has(k); });
    if (marked.length > 0) {
      return { values: null, why: fill(MD.WHY_UNRELIABLE, { lista: listed(marked.map(label)) }), marked: true };
    }
    return { values: values, why: null, marked: false };
  }

  function summaryOf(report, view) {
    if (view.old || view.mixed) {
      return [fill(MD.NO_SUMMARY, { motivo: view.old ? MD.WHY_OLD : MD.WHY_MIXED })];
    }
    const own = view.scope === "play" ? ["play"] : [];
    const distance = compared(report, view, PIDS, function (pid) {
      return ["players", pid].concat(own, ["movement", "distance_m"]);
    }, MD.WHY_NO_DISTANCE);
    const attack = compared(report, view, TIDS, function (tid) {
      return ["teams", tid].concat(own, ["positioning", "pct", "attack"]);
    }, MD.WHY_NO_ATTACK);
    if (distance.why !== null && attack.why !== null) {
      // con los dos por poco fiables basta el de los jugadores: el de su pareja sale de ellos
      const reasons = distance.marked && attack.marked ? [distance.why] : [distance.why, attack.why];
      return [fill(MD.NO_SUMMARY, { motivo: reasons.join("; ") })];
    }

    const scope = view.scope === "play" ? MD.SUMMARY_PLAY : MD.SUMMARY_WHOLE;
    let first;
    if (distance.why !== null) {
      first = fill(MD.NO_DISTANCE, { motivo: distance.why });
    } else {
      const top = Math.max.apply(null, distance.values);
      const near = [];
      distance.values.forEach(function (v, i) {
        if (top - v <= MD.SIMILAR_DISTANCE * top + MD.ROUNDING) {
          near.push({ nombre: view.labels[PIDS[i]], metros: fmt(v, "distance_m") });
        }
      });
      if (near.length === 1) {
        first = fill(MD.DISTANCE_ONE, { ambito: scope, nombre: near[0].nombre, metros: near[0].metros });
      } else {
        const items = listed(near.map(function (x) { return fill(MD.DISTANCE_ITEM, x); }));
        first = fill(near.length === PIDS.length ? MD.DISTANCE_ALL : MD.DISTANCE_SOME, { ambito: scope, lista: items });
      }
    }
    let second;
    if (attack.why !== null) {
      second = fill(MD.NO_ATTACK, { motivo: attack.why });
    } else {
      const a = attack.values[0];
      const b = attack.values[1];
      if (Math.abs(a - b) <= MD.SIMILAR_ATTACK + MD.ROUNDING) {
        second = fill(MD.ATTACK_SIMILAR, { ambito: scope, pareja1: view.labels.T1, pct1: fmt(a, "positioning_pct"),
          pareja2: view.labels.T2, pct2: fmt(b, "positioning_pct") });
      } else {
        second = fill(MD.ATTACK_ONE, { ambito: scope, pareja: view.labels[a > b ? "T1" : "T2"],
          pct: fmt(a > b ? a : b, "positioning_pct") });
      }
    }
    return [first, second];
  }

  function buildSummary(report, view, frag) {
    const section = el("section", null, "summary");
    section.appendChild(el("h2", MD.SUMMARY_TITLE));
    summaryOf(report, view).forEach(function (text) { section.appendChild(el("p", text)); });
    frag.appendChild(section);
  }

  function cardHead(view, key) {
    const h = el("h3");
    const name = el("span", view.labels[key]);
    name.className = "name";
    h.appendChild(name);
    if (view.marked.has(key)) {
      h.appendChild(document.createTextNode(" "));
      const mark = el("span", MD.UNRELIABLE);
      mark.className = "mark";
      h.appendChild(mark);
    }
    return h;
  }

  function figureList(header, values) {
    const dl = el("dl");
    values.forEach(function (v, i) {
      const row = el("div");
      row.appendChild(el("dt", header[i + 1]));
      row.appendChild(keepWhole(el("dd", v), v));
      dl.appendChild(row);
    });
    return dl;
  }

  // ------------------------------------------------------------------------------------------------------------
  // Mapa de calor (T-284, T-305, ADR-036): dibuja `play.map.grid_s` tal cual viene (ya plegado en una mitad por
  // Python), sin calcular ninguna cifra, sobre la pista entera. Rejilla CSS de <div> (sin SVG ni canvas) de `nx`
  // columnas x `2·ny` filas: cada celda expone su valor en el DOM. Celda (ix, iy) -> columna ix + 1, fila 2·ny - iy:
  // el calor queda en la mitad de abajo (fila 0 = fondo, abajo) y en la de arriba no se crea ninguna celda. Las líneas
  // de la pista son <div> posicionados en porcentaje, por encima del calor y sin capturar el puntero.
  // ------------------------------------------------------------------------------------------------------------

  // Sitio de `v` segundos en la escala común (T-310): logarítmica entre el menor valor > 0 (0) y el mayor (1). Con un
  // solo valor, o dos que sólo difieren en el redondeo de una suma, todos valen 1.
  function scaleAt(v, range) {
    if (range.max <= range.min * (1 + 1e-6)) {
      return 1;
    }
    return Math.log(v / range.min) / Math.log(range.max / range.min);
  }

  // Color de una celda con `v` segundos. Cada canal de COLOR_HIGH es <= el de COLOR_LOW, así que a más segundos el
  // color nunca es más claro. El color no se enseña como cifra.
  function cellColor(v, range) {
    const t = scaleAt(v, range);
    const c = MAP.COLOR_LOW.map(function (lo, i) {
      return Math.round(lo + (MAP.COLOR_HIGH[i] - lo) * t);
    });
    return "rgb(" + c.join(", ") + ")";
  }

  function secondsText(v) {
    return formatNumber(v, MAP.GRID_DECIMALS) + " s";
  }

  function legendItem(id, v, range) {
    const span = el("span", null, id);
    span.className = "legend-item";
    span.dataset.s = String(v);
    const sw = el("span");
    sw.className = "swatch";
    sw.style.backgroundColor = cellColor(v, range);
    span.appendChild(sw);
    span.appendChild(document.createTextNode(secondsText(v)));
    return span;
  }

  // Segundos de las muestras de la leyenda, de menos a más: el mínimo, el máximo y, entre medias, los de las celdas que
  // existen más cercanas a cada paso de la escala, si quedan a `LEGEND_MIN_GAP` de la anterior y del máximo (así dos
  // muestras vecinas se distinguen). Todas son valores del informe: se eligen, no se calculan.
  function legendValues(values, range) {
    if (range.max <= range.min * (1 + 1e-6)) {
      return [range.max];
    }
    const picks = [];
    for (let k = 1; k < MAP.LEGEND_STEPS - 1; k += 1) {
      const target = k / (MAP.LEGEND_STEPS - 1);
      let best = null;
      values.forEach(function (v) { // de menos a más: con empate se queda la de menos segundos
        if (best === null || Math.abs(scaleAt(v, range) - target) < Math.abs(scaleAt(best, range) - target)) {
          best = v;
        }
      });
      picks.push(best);
    }
    const out = [range.min];
    picks.forEach(function (v) {
      const t = scaleAt(v, range);
      if (t - scaleAt(out[out.length - 1], range) >= MAP.LEGEND_MIN_GAP && 1 - t >= MAP.LEGEND_MIN_GAP) {
        out.push(v);
      }
    });
    out.push(range.max);
    return out;
  }

  function courtLine(line, i) {
    const x0 = Math.min(line[0][0], line[1][0]);
    const x1 = Math.max(line[0][0], line[1][0]);
    const y0 = Math.min(line[0][1], line[1][1]);
    const y1 = Math.max(line[0][1], line[1][1]);
    const horizontal = y0 === y1;
    const e = el("div");
    e.className = "court-line " + (horizontal ? "court-line-h" : "court-line-v");
    e.dataset.line = String(i);
    e.style.left = String(100 * x0 / MAP.COURT.WIDTH) + "%";
    e.style.top = String(100 * (1 - y1 / MAP.COURT.LENGTH)) + "%";
    if (horizontal) {
      e.style.width = String(100 * (x1 - x0) / MAP.COURT.WIDTH) + "%";
    } else {
      e.style.height = String(100 * (y1 - y0) / MAP.COURT.LENGTH) + "%";
    }
    return e;
  }

  function buildCourt(grid, label, nx, ny, range) {
    const court = el("div");
    court.className = "court";
    court.setAttribute("role", "img");
    court.setAttribute("aria-label", "Mapa de calor de juego de " + label);
    court.style.gridTemplateColumns = "repeat(" + String(nx) + ", var(--cell))";
    court.style.gridTemplateRows = "repeat(" + String(2 * ny) + ", var(--cell))";
    grid.forEach(function (row, iy) {
      row.forEach(function (v, ix) {
        const c = el("div");
        c.className = "heatmap-cell";
        c.dataset.ix = String(ix);
        c.dataset.iy = String(iy);
        c.dataset.s = String(v);
        c.title = secondsText(v);
        c.style.gridColumn = String(ix + 1);
        c.style.gridRow = String(2 * ny - iy);
        if (v > 0) {
          c.style.backgroundColor = cellColor(v, range);
        }
        court.appendChild(c);
      });
    });
    MAP.COURT.LINES.forEach(function (line, i) { court.appendChild(courtLine(line, i)); });
    return court;
  }

  // Párrafo de cabecera del tiempo de juego: el mismo texto que `report_md.play_note`.
  function playNote(report) {
    if (isWithoutPlay(report.schema_version)) {
      return MD.PLAY_OLD_SCHEMA;
    }
    const play = report.play;
    const origin = "Origen de los puntos: " + MD.PLAY_SOURCE_LABELS[play.source] + ".";
    const auto = play.source === "marks" ? [] : [MD.PLAY_AUTO];
    if (play.n_points === null) {
      const why = MD.PLAY_UNAVAILABLE[missingReason(report.missing, "/play/n_points")];
      return [why, origin].concat(auto).join(" ");
    }
    const figures = "Puntos: " + String(play.n_points) + "; segundos de vídeo dentro de los puntos: " +
      fmt(play.inside_s, "play_s") + "; fuera: " + fmt(play.outside_s, "play_s") + ".";
    return [MD.PLAY_CAPTION, origin, figures].concat(auto).join(" ");
  }

  // Motivo (con su frase) de un jugador sin mapa de juego; null si tiene mapa.
  function playUnavailable(report, pid) {
    const play = report.players[pid].play;
    if (play !== null && play.map !== null) {
      return null;
    }
    const path = "/players/" + pid + "/play" + (play === null ? "" : "/map");
    return MD.PLAY_UNAVAILABLE[missingReason(report.missing, path)];
  }

  // Extremos de la escala común: el menor > 0 y el mayor entre las celdas de los cuatro, sin sumas ni medias; y los
  // valores distintos, de menos a más, de los que sale la leyenda.
  function gridRange(report) {
    const seen = new Set();
    PIDS.forEach(function (pid) {
      const grid = dig(report.players[pid].play, "map", "grid_s");
      if (grid === null) {
        return;
      }
      grid.forEach(function (row) {
        row.forEach(function (v) {
          if (v > 0) {
            seen.add(v);
          }
        });
      });
    });
    const values = Array.from(seen).sort(function (a, b) { return a - b; });
    if (values.length === 0) {
      return { min: null, max: null, values: values };
    }
    return { min: values[0], max: values[values.length - 1], values: values };
  }

  function buildFigure(report, view, pid, range) {
    const fig = el("figure", null, "heatmap-" + pid);
    fig.className = "heatmap";
    fig.appendChild(el("figcaption", MAP.TITLE));
    const why = playUnavailable(report, pid);
    if (why !== null) {
      const msg = el("p", why);
      msg.className = "heatmap-unavailable";
      fig.appendChild(msg);
    } else {
      const prm = report.meta.params.play;
      fig.appendChild(buildCourt(report.players[pid].play.map.grid_s, view.labels[pid], prm.nx, prm.ny, range));
    }
    return fig;
  }

  function buildLegend(report, range, frag) {  // la leyenda de la escala, siempre a la vista
    const legend = el("p", null, "heatmap-legend");
    if (range.max === null) {
      legend.textContent = MAP.EMPTY;
    } else {
      legend.appendChild(document.createTextNode(MAP.SCOPE));
      const shown = legendValues(range.values, range);
      shown.forEach(function (v, i) {
        const id = i === shown.length - 1 ? "heatmap-max" : (i === 0 ? "heatmap-min" : null);
        legend.appendChild(document.createTextNode(" "));
        legend.appendChild(legendItem(id, v, range));
      });
    }
    frag.appendChild(legend);
  }

  // Bajo los mapas (T-310): a la vista la leyenda, dos frases cortas y, en un plegable cerrado, todo lo demás que se
  // decía en T-308. `range` es null en un informe sin mapa (1.0 y 1.1).
  function buildMapNotes(report, range, frag) {
    const short = [];
    if (range !== null) {
      buildLegend(report, range, frag);
      if (PIDS.some(function (pid) { return playUnavailable(report, pid) === null; })) {
        short.push(MAP.SHORT_HALVES);
      }
    }
    short.push(MAP.SHORT_ESTIMATED);
    frag.appendChild(el("p", short.join(" "), "map-short"));
    const help = el("details", null, "map-help");
    help.appendChild(el("summary", MAP.HELP_TITLE));
    help.appendChild(el("p", MD.PLAYERS_NOTE, "players-main-note"));
    if (range !== null) {
      help.appendChild(el("p", MAP.NOTE + " Origen de los puntos: " + MD.PLAY_SOURCE_LABELS[report.play.source] + ".",
        "heatmap-note"));
      if (range.max !== null) {
        help.appendChild(el("p", MAP.HELP, "legend-help"));
      }
    }
    frag.appendChild(help);
  }

  function buildPlayers(report, view, frag) {
    frag.appendChild(el("h2", "Jugadores"));
    const withMap = !isWithoutPlay(report.schema_version);
    const range = withMap ? gridRange(report) : null;
    const missing = missingNotes(view, MD.NO_DATA_PHRASES);
    const box = el("div", null, "heatmaps");
    box.className = "cards";
    PIDS.forEach(function (pid) {
      const base = ["players", pid].concat(view.scope === "play" ? ["play"] : []);
      const values = ["distance_m", "mean_speed", "max_speed"].map(function (k) {
        return missing.cell(report, pid, base.concat(["movement", k]), k);
      }).concat(ZONES.map(function (z) {
        return missing.cell(report, pid, base.concat(["zone_pct", z]), "zone_pct");
      }));
      const card = el("article", null, "card-" + pid);
      card.className = "card";
      card.appendChild(cardHead(view, pid));
      if (withMap) {
        card.appendChild(buildFigure(report, view, pid, range));
      }
      card.appendChild(figureList(MD.MAIN_PLAYER_HEADER, values));
      box.appendChild(card);
    });
    frag.appendChild(box);
    appendLines(frag, "players-missing", missing.lines);
    buildMapNotes(report, range, frag);
  }

  function buildTeams(report, view, frag) {
    frag.appendChild(el("h2", "Parejas"));
    const missing = missingNotes(view, MD.TEAM_NO_DATA_PHRASES);
    const box = el("div", null, "teams-cards");
    box.className = "cards";
    TIDS.forEach(function (tid) {
      let values;
      if (view.mixed) {
        values = MD.MAIN_TEAM_HEADER.slice(1).map(function () { return MD.NOT_RELIABLE; });
      } else {
        const base = ["teams", tid].concat(view.scope === "play" ? ["play"] : []);
        const got = transitionCount(report, base.concat(["positioning"]));
        values = [
          missing.cell(report, tid, base.concat(["partners", "separation", "mean_m"]), "separation_mean_m"),
          missing.cell(report, tid, base.concat(["partners", "area_m2"]), "area_m2")
        ].concat(POSITIONS.map(function (s) {
          return missing.cell(report, tid, base.concat(["positioning", "pct", s]), "positioning_pct");
        })).concat([got.reason !== null ? missing.note(tid, got.reason, got.path) : String(got.value)]);
      }
      const card = el("article", null, "team-" + tid);
      card.className = "card";
      card.appendChild(cardHead(view, tid));
      card.appendChild(figureList(MD.MAIN_TEAM_HEADER, values));
      box.appendChild(card);
    });
    frag.appendChild(box);
    appendLines(frag, "teams-missing", missing.lines);
    frag.appendChild(el("p", MD.TEAMS_NOTE, "teams-main-note"));
    if (view.old || report.names === null) {
      frag.appendChild(el("p", TIDS.map(function (tid) {
        return tid + ": " + report.teams[tid].players.join(" y ") + ".";
      }).join(" "), "team-members"));
    }
  }

  // Táctica (T-321): las dos divisiones de la pista no salen en la misma lista. Como `report_md._main_tactics`.
  function tacticsPath(view, group, id) {
    return [group, id].concat(view.scope === "play" ? ["play"] : [], ["tactics"]);
  }

  function tacticsLimits(report) {
    const out = {};
    Object.keys(report.meta.params.tactics).forEach(function (k) {
      out[k] = fmt(report.meta.params.tactics[k], "tactics_limit");
    });
    return out;
  }

  function buildTactics(report, view, frag) {
    if (!hasTactics(report)) {
      return;
    }
    const limits = tacticsLimits(report);
    const section = el("section", null, "tactics");
    section.appendChild(el("h2", MD.TACTICS_TITLE));
    const group = function (id, ids, name, keys, header, phrases, note) {
      const missing = missingNotes(view, phrases);
      const box = el("div", null, id);
      box.className = "cards";
      ids.forEach(function (key) {
        const values = keys.map(function (entry) {
          if (name === "teams" && view.mixed) {
            return MD.NOT_RELIABLE;
          }
          return missing.cell(report, key, tacticsPath(view, name, key).concat(entry[0]), entry[1]);
        });
        const card = el("article", null, "tactics-" + key);
        card.className = "card";
        card.appendChild(cardHead(view, key));
        card.appendChild(figureList(header, values));
        box.appendChild(card);
      });
      section.appendChild(box);
      appendLines(section, id + "-missing", missing.lines);
      section.appendChild(el("p", fill(note, limits), id + "-note"));
    };
    group("tactics-players", PIDS, "players", MD.TACTICS_PLAYER_KEYS, MD.TACTICS_PLAYER_HEADER, MD.NO_DATA_PHRASES,
      MD.TACTICS_PLAYERS_NOTE);
    group("tactics-teams", TIDS, "teams", MD.TACTICS_TEAM_KEYS, MD.TACTICS_TEAM_HEADER, MD.TEAM_NO_DATA_PHRASES,
      MD.TACTICS_TEAMS_NOTE);
    frag.appendChild(section);
  }

  // Las dos tablas del partido entero, con «—» en los null (`report_md._whole_tactics`).
  function buildTacticsDetails(report, view, box) {
    if (!hasTactics(report)) {
      return;
    }
    const cells = function (node, keys) {
      return keys.map(function (entry) { return fmt(dig.apply(null, [node].concat(entry[0])), entry[1]); });
    };
    box.appendChild(el("h3", MD.TACTICS_TITLE + ", partido entero"));
    box.appendChild(buildTable("tactics-players-table", MD.TACTICS_PLAYER_HEADER, PIDS.map(function (pid) {
      return [tag(view, pid)].concat(cells(report.players[pid].tactics, MD.TACTICS_PLAYER_KEYS));
    })));
    box.appendChild(buildTable("tactics-teams-table", MD.TACTICS_TEAM_HEADER, TIDS.map(function (tid) {
      return [tag(view, tid)].concat(view.mixed
        ? MD.TACTICS_TEAM_KEYS.map(function () { return MD.NOT_RELIABLE; })
        : cells(report.teams[tid].tactics, MD.TACTICS_TEAM_KEYS));
    })));
    box.appendChild(el("p", fill(MD.TACTICS_WINDOW_NOTE, tacticsLimits(report)), "tactics-window"));
  }

  // Golpes, rallies y winners, o la frase de que no hay pelota. Devuelve los rallies para el vídeo.
  function buildBall(report, view, frag) {
    const ball = report.ball;
    if (ball.shots === null) {
      frag.appendChild(el("p", MD.BALL_NONE, "ball-none"));
      return [];
    }
    frag.appendChild(el("h2", "Golpes"));
    if (view.ballNote !== null) {
      frag.appendChild(el("p", view.ballNote, "ball-whole"));
    }
    const missing = missingNotes(view, MD.NO_DATA_PHRASES);
    const srow = PIDS.map(function (pid) {
      const base = ["players", pid, "shots"];
      const s = report.players[pid].shots;
      return [tag(view, pid)].concat(["n_shots", "n_with_speed", "mean_speed_kmh", "max_speed_kmh"].map(
        function (k, i) {
          return missing.cell(report, pid, s === null ? base : base.concat([k]), i < 2 ? null : "speed_kmh");
        }));
    });
    frag.appendChild(buildTable("shots-table", MD.SHOT_HEADER, srow));
    appendLines(frag, "shots-missing", missing.lines);
    frag.appendChild(el("p", "Golpes sin asignar: " + String(ball.shots.n_unassigned) + " de " +
      String(ball.shots.n_hits) + ". " + MD.SHOTS_NOTE, "shots-note"));

    frag.appendChild(el("h2", "Rallies"));
    let rallies = [];
    if (ball.rallies === null) {
      frag.appendChild(el("p", MD.NO_PRESENCE, "rallies-unavailable"));
    } else {
      rallies = ball.rallies.rallies;
      const rrow = rallies.map(function (r, i) {
        return [String(i + 1), formatNumber(r.start, 2), formatNumber(r.end, 2), String(r.n_hits)];
      });
      frag.appendChild(buildTable("rallies-table", RALLY_HEADER, rrow));
    }

    // Winners y errores: sólo se copian cifras del informe, sin sumas
    frag.appendChild(el("h2", MD.WE_TITLE));
    if (report.schema_version === "1.0") {
      frag.appendChild(el("p", MD.WE_SCHEMA_10, "we-unavailable"));
    } else if (report.points === null) {
      frag.appendChild(el("p", MD.WE_UNAVAILABLE[missingReason(report.missing, "/points")], "we-unavailable"));
    } else {
      const notes = {
        players: missingNotes(view, MD.NO_DATA_PHRASES),
        teams: missingNotes(view, MD.TEAM_NO_DATA_PHRASES)
      };
      const cells = function (group, key) {
        const we = report[group][key].winners_errors;
        if (we === null) {
          const got = lookup(report, [group, key, "winners_errors"]);
          const none = notes[group].note(key, got.reason, got.path);
          return [none, none];
        }
        return [String(we.winners), String(we.errors)];
      };
      const wrow = PIDS.map(function (pid) {
        return [tag(view, pid)].concat(cells("players", pid));
      }).concat(TIDS.map(function (tid) {
        return [tag(view, tid)].concat(view.mixed ? [MD.NOT_RELIABLE, MD.NOT_RELIABLE] : cells("teams", tid));
      }));
      if (view.winnersNote !== null) {
        frag.appendChild(el("p", view.winnersNote, "winners-not-marks"));
      }
      frag.appendChild(buildTable("we-table", MD.WE_HEADER, wrow));
      appendLines(frag, "we-missing", notes.players.lines.concat(notes.teams.lines));
      const un = report.points.unattributed;
      const reasons = MD.UNATTRIBUTED_LABELS.filter(function (pair) { return un[pair[0]] > 0; })
        .map(function (pair) { return pair[1] + " " + String(un[pair[0]]); });
      frag.appendChild(el("p", "Puntos detectados: " + String(report.points.n_points) +
        "; atribuidos a un jugador: " + String(report.points.n_attributed) + "; sin atribuir por motivo: " +
        (reasons.length > 0 ? reasons.join(", ") : "ninguno") + ". " + MD.WE_NOTE_TAIL, "we-note"));
    }
    return rallies;
  }

  function buildPlayDetails(report, view, box) {
    box.appendChild(el("h3", "Tiempo de juego"));
    if (isWithoutPlay(report.schema_version)) {
      box.appendChild(el("p", playNote(report), "play-old"));
      return;
    }
    box.appendChild(el("p", playNote(report), "play-note"));
    if (report.play.n_points === null) {
      return;
    }
    const rows = PIDS.map(function (pid) {
      const play = report.players[pid].play;
      return [tag(view, pid)]
        .concat(ZONES.map(function (z) { return fmt(dig(play, "map", "zones_s", z), "play_s"); }))
        .concat([fmt(dig(play, "inside_s"), "play_s"), fmt(dig(play, "outside_s"), "play_s")]);
    });
    box.appendChild(buildTable("play-table", MD.PLAY_HEADER, rows));
    appendLines(box, "play-missing", PIDS.filter(function (pid) { return playUnavailable(report, pid) !== null; })
      .map(function (pid) { return view.labels[pid] + ": " + playUnavailable(report, pid); }));
  }

  function reliabilityNote(report) {
    const prm = report.meta.params.reliability;
    const limit = function (k) { return fmt(prm[k], "reliability_limit"); };
    return "Se avisa si las parejas salen mezcladas más del " + limit("mixed_pct") + " % del tiempo, contando rachas " +
      "de " + limit("mixed_run_s") + " s o más, o si no se sabe dónde está un jugador más del " +
      limit("no_position_pct") + " % del tiempo. " + MD.BLIND_SPOTS;
  }

  // Lo plegado: las tablas y notas del partido entero, los tiempos por zona y los límites de fiabilidad.
  function buildDetails(report, view, frag) {
    const meta = report.meta;
    const prm = meta.params;
    const box = el("details", null, "technical");
    box.appendChild(el("summary", MD.DETAILS_TITLE));
    box.appendChild(el("p", "Esquema " + report.schema_version + " · " + String(meta.n_frames) +
      " fotogramas · " + fmt(meta.duration_s, "duration_s") + " s · " + fmt(meta.fps, "fps") + " fps",
      "report-meta"));

    box.appendChild(el("h3", "Jugadores, partido entero"));
    const prow = PIDS.map(function (pid) {
      const p = report.players[pid];
      return [
        tag(view, pid), view.labels[p.team],
        fmt(dig(p.movement, "distance_m"), "distance_m"),
        fmt(dig(p.movement, "mean_speed"), "mean_speed"),
        fmt(dig(p.movement, "max_speed"), "max_speed"),
        fmt(dig(p.zone_pct, "net"), "zone_pct"),
        fmt(dig(p.zone_pct, "transition"), "zone_pct"),
        fmt(dig(p.zone_pct, "defense"), "zone_pct")
      ];
    });
    box.appendChild(buildTable("players-table", MD.PLAYER_HEADER, prow));
    box.appendChild(el("p",
      "Velocidades de jugador: horizontales en el suelo, estimadas del punto de apoyo suavizado; la distancia y la " +
      "máxima no cuentan los desplazamientos más lentos que " + fmt(prm.movement.gate_speed, "gate_speed") +
      " m/s (puerta de parada). Red / transición / fondo: % del tiempo con posición.", "players-note"));

    box.appendChild(el("h3", "Parejas, partido entero"));
    const trow = TIDS.map(function (tid) {
      const t = report.teams[tid];
      const pa = t.partners;
      const po = t.positioning;
      const figures = view.mixed
        ? MD.TEAM_HEADER.slice(2).map(function () { return MD.NOT_RELIABLE; })
        : [
          fmt(dig(pa, "separation", "mean_m"), "separation_mean_m"),
          fmt(dig(pa, "area_m2"), "area_m2"),
          fmt(dig(po, "pct", "attack"), "positioning_pct"),
          fmt(dig(po, "pct", "mixed"), "positioning_pct"),
          fmt(dig(po, "pct", "defense"), "positioning_pct"),
          po === null || POSITIONS.every(function (s) { return po.pct[s] === null; })
            ? MD.DASH : String(po.transitions.length)
        ];
      return [tag(view, tid), t.players.map(function (p) { return view.labels[p]; }).join(", ")].concat(figures);
    });
    box.appendChild(buildTable("teams-table", MD.TEAM_HEADER, trow));
    let bias = "";
    if (prm.partners.area_bias === "overestimate") {
      bias = "Cobertura aproximada: área del casco convexo de las posiciones de los dos compañeros; con ruido de " +
        "detección se sobrestima (sesgo de un solo signo). ";
    }
    box.appendChild(el("p", bias +
      "Ataque / mixto / defensa: % del tiempo con dato de los dos. Una transición exige que el estado nuevo dure " +
      "al menos " + fmt(prm.positioning.min_dwell_s, "min_dwell_s") + " s; un estado de duración parecida puede " +
      "contar o no según el ruido.", "teams-note"));

    buildTacticsDetails(report, view, box);

    box.appendChild(el("h3", "Tiempo por mitad y zona"));
    box.appendChild(el("p", MD.ZONES_CAPTION, "zones-caption"));
    box.appendChild(buildTable("zones-table", MD.ZONES_HEADER, PIDS.map(function (pid) {
      const occ = report.players[pid].occupancy;
      return [tag(view, pid)].concat(MD.ZONES_KEYS.map(function (k) {
        return fmt(dig(occ, "zones_s", k[0], k[1]), "zones_s");
      }));
    })));

    buildPlayDetails(report, view, box);
    if (!view.old) {
      box.appendChild(el("h3", "Fiabilidad"));
      box.appendChild(el("p", reliabilityNote(report), "reliability-note"));
    }
    frag.appendChild(box);
  }

  function buildReport(report) {
    const view = viewOf(report);
    const frag = document.createDocumentFragment();
    appendLines(frag, "warnings", view.warnings);
    buildSummary(report, view, frag);
    buildPlayers(report, view, frag);
    buildTeams(report, view, frag);
    buildTactics(report, view, frag);
    const rallies = buildBall(report, view, frag);
    buildDetails(report, view, frag);
    return { fragment: frag, rallies: rallies };
  }

  // ------------------------------------------------------------------------------------------------------------
  // Página
  // ------------------------------------------------------------------------------------------------------------

  const reportFile = document.getElementById("report-file");
  const videoFile = document.getElementById("video-file");
  const errorBox = document.getElementById("error");
  const video = document.getElementById("video");
  const videoError = document.getElementById("video-error");
  const reportBox = document.getElementById("report");
  const pickers = document.getElementById("pickers");
  const toggle = document.getElementById("change-files");
  const data = document.body.dataset;
  data.reportLoads = "0";
  data.videoLoads = "0";

  let rallyTimes = [];   // [{start, end}] tal cual del JSON (nunca releídos del texto de las celdas)
  let rallyRows = [];
  let videoUrl = null;

  function videoReady() {
    return Boolean(video.currentSrc) && video.readyState >= 1;
  }

  function updateActive() {
    const t = videoReady() ? video.currentTime : null;
    rallyRows.forEach(function (tr, i) {
      const on = t !== null && rallyTimes[i].start <= t && t < rallyTimes[i].end;
      tr.classList.toggle("active", on);
      if (on) {
        tr.setAttribute("aria-current", "true");
      } else {
        tr.removeAttribute("aria-current");
      }
    });
  }

  function seekToRally(i) {
    if (!videoReady()) {
      return;
    }
    video.currentTime = rallyTimes[i].start;
  }

  // Selectores de fichero (T-310): con un informe cargado se recogen tras el botón; sin él, o con un error, a la vista.
  function setPickers(open) {
    pickers.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
  }

  // Recoge los selectores; si el foco estaba en uno, pasa al botón para que no se pierda al ocultarlo.
  function foldPickers() {
    const focused = pickers.contains(document.activeElement);
    toggle.hidden = false;
    setPickers(false);
    if (focused) {
      toggle.focus();
    }
  }

  function showPickersOnly() {
    const focused = document.activeElement === toggle;
    setPickers(true);
    toggle.hidden = true;
    if (focused) {
      reportFile.focus();
    }
  }

  function clearReport() {
    reportBox.replaceChildren();
    reportBox.hidden = true;
    rallyTimes = [];
    rallyRows = [];
  }

  function showError(message) {
    clearReport();
    errorBox.textContent = message;
    errorBox.hidden = false;
    showPickersOnly();
    data.reportState = "error";
  }

  function showReport(report) {
    const built = buildReport(report);
    reportBox.replaceChildren(built.fragment);
    reportBox.hidden = false;
    errorBox.textContent = "";
    errorBox.hidden = true;
    rallyTimes = built.rallies.map(function (r) { return { start: r.start, end: r.end }; });
    const table = document.getElementById("rallies-table");
    rallyRows = table ? Array.prototype.slice.call(table.tBodies[0].rows) : [];
    rallyRows.forEach(function (tr, i) {
      tr.tabIndex = 0;
      tr.addEventListener("click", function () { seekToRally(i); });
      tr.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter") {
          seekToRally(i);
        }
      });
    });
    foldPickers();
    data.reportState = "ready";
    updateActive();
  }

  function processText(text) {
    try {
      let report;
      try {
        report = JSON.parse(text);
      } catch (e) {
        throw new ReportError("No es un JSON válido: " + e.message);
      }
      validate(report);
      showReport(report);
    } catch (e) {
      showError(e instanceof ReportError ? e.message : "No se puede mostrar el informe: " + e.message);
    }
  }

  reportFile.addEventListener("change", function () {
    const file = reportFile.files && reportFile.files[0];
    if (!file) {
      return;
    }
    file.text().then(processText, function () {
      showError("No se puede leer el fichero del informe.");
    }).then(function () {
      reportFile.value = "";
      data.reportLoads = String(Number(data.reportLoads) + 1);
    });
  });

  videoFile.addEventListener("change", function () {
    const file = videoFile.files && videoFile.files[0];
    if (!file) {
      return;
    }
    if (videoUrl) {
      URL.revokeObjectURL(videoUrl);
    }
    videoError.hidden = true;
    video.hidden = false; // hasta que se elige uno, el vídeo no ocupa sitio
    videoUrl = URL.createObjectURL(file);
    video.src = videoUrl;
    videoFile.value = "";
    if (!reportBox.hidden) {
      foldPickers();
    }
  });

  toggle.addEventListener("click", function () { setPickers(pickers.hidden); });

  video.addEventListener("loadedmetadata", function () {
    data.videoLoads = String(Number(data.videoLoads) + 1);
    updateActive();
  });
  video.addEventListener("timeupdate", updateActive);
  video.addEventListener("seeked", updateActive);
  video.addEventListener("emptied", updateActive);
  video.addEventListener("error", function () {
    if (video.currentSrc) {
      videoError.hidden = false;
      setPickers(true); // para elegir otro vídeo; el botón queda como estaba
    }
  });

  window.PadelReportPlayer = { formatNumber: formatNumber };
}());
