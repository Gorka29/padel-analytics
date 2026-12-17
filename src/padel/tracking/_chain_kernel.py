"""Núcleo compilado (numba) del ajuste de la cadena de arcos de `ball_events.fit_chain` (T-028).

Mismo modelo y mismas operaciones que la versión numpy (`ball_events._fit_chain_numpy`), pero
sin la sobrecarga de Python por llamada: la segmentación hace miles de ajustes pequeños por
golpe (~30–60 observaciones, ≤ 20 incógnitas) y casi todo el tiempo se iba en crear arrays y
llamar a numpy, no en el álgebra.

Diferencias de cálculo (sólo de redondeo; la solución con restricciones es única):
  * la base del núcleo de las restricciones sale de una SVD en lugar de la QR completa (numba
    no la tiene);
  * los mínimos cuadrados van por QR en lugar de `lstsq` (SVD), 2–3× más rápido; si R está
    cerca de perder rango se vuelve a `lstsq` (norma mínima, como numpy).
Test de equivalencia con la versión numpy: diferencias ≲ 1e-11 relativas. En la búsqueda,
una decisión muy ajustada puede caer del otro lado (medido: 1 de 4 semillas × 20 golpes,
mismos aciertos y error del bote algo menor).

Codificación de los contactos: `ct` instantes ordenados, `caxis` eje normal del plano (−1 =
contacto libre), `cval` valor del plano, `ckap` factor tangencial κ.
"""

from __future__ import annotations

import numpy as np
from numba import njit

RANK_TOL = 1e-12  # como el pivote mínimo de la QR de la versión numpy
EPS = float(np.finfo(np.float64).eps)  # rcond=None de numpy: eps · max(filas, columnas)


@njit(cache=True)
def _solve_ls(A, b, rcond):
    """Mínimos cuadrados por QR (2–3× más rápido que `lstsq`, que hace una SVD). Si R está
    cerca de perder rango se usa `lstsq` (solución de norma mínima, como numpy), de modo que
    los casos degenerados dan lo mismo que la versión de referencia."""
    if A.shape[0] < A.shape[1]:  # menos filas que incógnitas: norma mínima
        return np.linalg.lstsq(A, b, rcond)[0]
    Q, R = np.linalg.qr(A)
    k = R.shape[0]
    rmax = 0.0
    rmin = np.inf
    for i in range(k):
        r = abs(R[i, i])
        rmax = max(rmax, r)
        rmin = min(rmin, r)
    if k == 0 or rmin <= 1e3 * rcond * rmax:
        return np.linalg.lstsq(A, b, rcond)[0]
    qtb = np.ascontiguousarray(Q.T) @ b
    y = np.empty(k)
    for i in range(k - 1, -1, -1):  # sustitución hacia atrás con R triangular superior
        acc = qtb[i]
        for j in range(i + 1, k):
            acc -= R[i, j] * y[j]
        y[i] = acc / R[i, i]
    return y


@njit(cache=True)
def fit_chain_kernel(P, t, uv, ct, caxis, cval, ckap, iters, g):
    """Devuelve (ok, rss, n_filas, puntos (m,3), v_in (m,3), v_out (m,3))."""
    n = t.shape[0]
    m = ct.shape[0]
    n_z = 6
    for k in range(m):
        n_z += 3 if caxis[k] < 0 else 1
    pts = np.zeros((m, 3))
    vin = np.zeros((m, 3))
    vout = np.zeros((m, 3))

    # estado al inicio de cada tramo: pos = SP z + Sp, vel = SV z + Sv
    SP = np.zeros((m + 1, 3, n_z))
    Sp = np.zeros((m + 1, 3))
    SV = np.zeros((m + 1, 3, n_z))
    Sv = np.zeros((m + 1, 3))
    start = np.empty(m + 1)
    start[0] = t[0]
    for i in range(3):
        SP[0, i, i] = 1.0
        SV[0, i, 3 + i] = 1.0
    # estado en cada contacto (para devolver punto y velocidades)
    CP = np.zeros((m, 3, n_z))
    Cp = np.zeros((m, 3))
    CV = np.zeros((m, 3, n_z))
    Cv = np.zeros((m, 3))
    n_cons = 0
    for k in range(m):
        if caxis[k] >= 0:
            n_cons += 1
    C = np.zeros((n_cons, n_z))
    dcons = np.zeros(n_cons)
    col = 6
    kc = 0
    for k in range(m):
        d = ct[k] - start[k]
        for i in range(3):
            for j in range(n_z):
                CP[k, i, j] = SP[k, i, j] + SV[k, i, j] * d
                CV[k, i, j] = SV[k, i, j]
            Cp[k, i] = Sp[k, i] + Sv[k, i] * d
            Cv[k, i] = Sv[k, i]
        Cp[k, 2] -= 0.5 * g * d * d
        Cv[k, 2] -= g * d
        # salida del contacto
        if caxis[k] < 0:
            for i in range(3):
                SV[k + 1, i, col + i] = 1.0
            col += 3
        else:
            ax = caxis[k]
            for j in range(n_z):
                C[kc, j] = CP[k, ax, j]
            dcons[kc] = cval[k] - Cp[k, ax]
            kc += 1
            SV[k + 1, ax, col] = 1.0
            col += 1
            for i in range(3):
                if i != ax:
                    for j in range(n_z):
                        SV[k + 1, i, j] = CV[k, i, j] * ckap[k]
                    Sv[k + 1, i] = Cv[k, i] * ckap[k]
        for i in range(3):
            for j in range(n_z):
                SP[k + 1, i, j] = CP[k, i, j]
            Sp[k + 1, i] = Cp[k, i]
        start[k + 1] = ct[k]

    # filas de reproyección (algebraicas) y posición de cada observación como función de z
    Mx = np.empty((n, 3, n_z))
    bx = np.empty((n, 3))
    rows = np.empty((2 * n, n_z))
    rhs = np.empty(2 * n)
    s = 0
    for o in range(n):
        while s < m and t[o] >= start[s + 1]:
            s += 1
        a = t[o] - start[s]
        for i in range(3):
            for j in range(n_z):
                Mx[o, i, j] = SP[s, i, j] + SV[s, i, j] * a
            bx[o, i] = Sp[s, i] + Sv[s, i] * a
        bx[o, 2] -= 0.5 * g * a * a
        for r in range(2):
            av0 = uv[o, r] * P[2, 0] - P[r, 0]
            av1 = uv[o, r] * P[2, 1] - P[r, 1]
            av2 = uv[o, r] * P[2, 2] - P[r, 2]
            av3 = uv[o, r] * P[2, 3] - P[r, 3]
            for j in range(n_z):
                rows[2 * o + r, j] = av0 * Mx[o, 0, j] + av1 * Mx[o, 1, j] + av2 * Mx[o, 2, j]
            rhs[2 * o + r] = -(av0 * bx[o, 0] + av1 * bx[o, 1] + av2 * bx[o, 2] + av3)

    # restricciones C z = d: z = z0 + N y (N base del núcleo de C)
    if n_cons > 0:
        U, sv, Vt = np.linalg.svd(C)
        if sv[n_cons - 1] < RANK_TOL:
            return False, np.inf, 2 * n, pts, vin, vout
        tmp = (U.T @ dcons) / sv
        z0 = np.ascontiguousarray(Vt[:n_cons].T) @ tmp
        N = np.ascontiguousarray(Vt[n_cons:].T)
    else:
        z0 = np.zeros(n_z)
        N = np.eye(n_z)
    RN = rows @ N
    r0 = rhs - rows @ z0
    w = np.ones(2 * n)
    rcond = EPS * max(2 * n, RN.shape[1])
    z = z0.copy()
    X = np.empty((n, 3))
    depth = np.empty(n)
    A = np.empty_like(RN)
    b = np.empty(2 * n)
    for _ in range(iters + 1):
        for r in range(2 * n):
            for j in range(RN.shape[1]):
                A[r, j] = RN[r, j] * w[r]
            b[r] = r0[r] * w[r]
        y = _solve_ls(A, b, rcond)
        z = z0 + N @ y
        any_low = False
        for o in range(n):
            for i in range(3):
                acc = bx[o, i]
                for j in range(n_z):
                    acc += Mx[o, i, j] * z[j]
                X[o, i] = acc
            depth[o] = X[o, 0] * P[2, 0] + X[o, 1] * P[2, 1] + X[o, 2] * P[2, 2] + P[2, 3]
            if depth[o] <= 0.1:
                any_low = True
        if any_low:
            if n_cons > 0:
                return False, np.inf, 2 * n, pts, vin, vout
            # sin anclajes el arco libre puede salir detrás de la cámara: como en numpy, todas
            # las profundidades se acotan por abajo a 1 (no sólo las que fallan)
            for o in range(n):
                depth[o] = max(depth[o], 1.0)
        for o in range(n):
            w[2 * o] = 1.0 / depth[o]
            w[2 * o + 1] = 1.0 / depth[o]
    rss = 0.0
    for o in range(n):
        u0 = X[o, 0] * P[0, 0] + X[o, 1] * P[0, 1] + X[o, 2] * P[0, 2] + P[0, 3]
        v0 = X[o, 0] * P[1, 0] + X[o, 1] * P[1, 1] + X[o, 2] * P[1, 2] + P[1, 3]
        w0 = X[o, 0] * P[2, 0] + X[o, 1] * P[2, 1] + X[o, 2] * P[2, 2] + P[2, 3]
        du = u0 / w0 - uv[o, 0]
        dv = v0 / w0 - uv[o, 1]
        rss += du * du + dv * dv
    for k in range(m):
        for i in range(3):
            pts[k, i] = Cp[k, i]
            vin[k, i] = Cv[k, i]
            vout[k, i] = Sv[k + 1, i]
            for j in range(n_z):
                pts[k, i] += CP[k, i, j] * z[j]
                vin[k, i] += CV[k, i, j] * z[j]
                vout[k, i] += SV[k + 1, i, j] * z[j]
    return True, rss, 2 * n, pts, vin, vout


# ---------------------------------------------------------------- arrastre conocido linealizado (T-027, ADR-028)
@njit(cache=True)
def _e12(c, tau):
    """(E1, E2, e^{−cτ}) del arrastre lineal v̇ = −c·v: E1 = (1 − e^{−cτ})/c, E2 = (τ − E1)/c.

    Con x = c·τ pequeño (|x| < 1e-3, umbral sobre el producto y no sobre c) se usa la serie E1 = τ(1 − x/2 + x²/6 −
    x³/24), E2 = τ²(½ − x/6 + x²/24 − x³/120): (τ − E1)/c cancelaba todos los dígitos con c ≲ 1e-5. Fuera, E1 por
    `expm1`. Con c = 0 da E1 = τ, E2 = τ²/2 y decaimiento 1 (las expresiones de `fit_chain_kernel`)."""
    x = c * tau
    ex = np.exp(-x)
    if abs(x) < 1e-3:
        e1 = tau * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0)))
        e2 = tau * tau * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)))
        return e1, e2, ex
    e1 = -np.expm1(-x) / c
    return e1, (tau - e1) / c, ex


@njit(cache=True)
def _fit_chain_c(P, t, uv, ct, caxis, cval, ckap, iters, g, cseg):
    """Un ajuste de la cadena con arrastre lineal `cseg[s]` (s⁻¹) constante en cada tramo s (m + 1 tramos).
    Como `fit_chain_kernel` pero con E1/E2/decaimiento en lugar de d, ½d² y 1. Devuelve (ok, rss, n_filas,
    puntos, v_in, v_out, velocidad al inicio de cada tramo (m+1, 3))."""
    n = t.shape[0]
    m = ct.shape[0]
    n_z = 6
    for k in range(m):
        n_z += 3 if caxis[k] < 0 else 1
    pts = np.zeros((m, 3))
    vin = np.zeros((m, 3))
    vout = np.zeros((m, 3))
    vst = np.zeros((m + 1, 3))

    SP = np.zeros((m + 1, 3, n_z))
    Sp = np.zeros((m + 1, 3))
    SV = np.zeros((m + 1, 3, n_z))
    Sv = np.zeros((m + 1, 3))
    start = np.empty(m + 1)
    start[0] = t[0]
    for i in range(3):
        SP[0, i, i] = 1.0
        SV[0, i, 3 + i] = 1.0
    CP = np.zeros((m, 3, n_z))
    Cp = np.zeros((m, 3))
    CV = np.zeros((m, 3, n_z))
    Cv = np.zeros((m, 3))
    n_cons = 0
    for k in range(m):
        if caxis[k] >= 0:
            n_cons += 1
    C = np.zeros((n_cons, n_z))
    dcons = np.zeros(n_cons)
    col = 6
    kc = 0
    for k in range(m):
        d = ct[k] - start[k]
        e1, e2, ex = _e12(cseg[k], d)
        for i in range(3):
            for j in range(n_z):
                CP[k, i, j] = SP[k, i, j] + SV[k, i, j] * e1
                CV[k, i, j] = SV[k, i, j] * ex
            Cp[k, i] = Sp[k, i] + Sv[k, i] * e1
            Cv[k, i] = Sv[k, i] * ex
        Cp[k, 2] -= g * e2
        Cv[k, 2] -= g * e1
        if caxis[k] < 0:
            for i in range(3):
                SV[k + 1, i, col + i] = 1.0
            col += 3
        else:
            ax = caxis[k]
            for j in range(n_z):
                C[kc, j] = CP[k, ax, j]
            dcons[kc] = cval[k] - Cp[k, ax]
            kc += 1
            SV[k + 1, ax, col] = 1.0
            col += 1
            for i in range(3):
                if i != ax:
                    for j in range(n_z):
                        SV[k + 1, i, j] = CV[k, i, j] * ckap[k]
                    Sv[k + 1, i] = Cv[k, i] * ckap[k]
        for i in range(3):
            for j in range(n_z):
                SP[k + 1, i, j] = CP[k, i, j]
            Sp[k + 1, i] = Cp[k, i]
        start[k + 1] = ct[k]

    Mx = np.empty((n, 3, n_z))
    bx = np.empty((n, 3))
    rows = np.empty((2 * n, n_z))
    rhs = np.empty(2 * n)
    s = 0
    for o in range(n):
        while s < m and t[o] >= start[s + 1]:
            s += 1
        a = t[o] - start[s]
        e1, e2, _ex = _e12(cseg[s], a)
        for i in range(3):
            for j in range(n_z):
                Mx[o, i, j] = SP[s, i, j] + SV[s, i, j] * e1
            bx[o, i] = Sp[s, i] + Sv[s, i] * e1
        bx[o, 2] -= g * e2
        for r in range(2):
            av0 = uv[o, r] * P[2, 0] - P[r, 0]
            av1 = uv[o, r] * P[2, 1] - P[r, 1]
            av2 = uv[o, r] * P[2, 2] - P[r, 2]
            av3 = uv[o, r] * P[2, 3] - P[r, 3]
            for j in range(n_z):
                rows[2 * o + r, j] = av0 * Mx[o, 0, j] + av1 * Mx[o, 1, j] + av2 * Mx[o, 2, j]
            rhs[2 * o + r] = -(av0 * bx[o, 0] + av1 * bx[o, 1] + av2 * bx[o, 2] + av3)

    if n_cons > 0:
        U, sv, Vt = np.linalg.svd(C)
        if sv[n_cons - 1] < RANK_TOL:
            return False, np.inf, 2 * n, pts, vin, vout, vst
        tmp = (U.T @ dcons) / sv
        z0 = np.ascontiguousarray(Vt[:n_cons].T) @ tmp
        N = np.ascontiguousarray(Vt[n_cons:].T)
    else:
        z0 = np.zeros(n_z)
        N = np.eye(n_z)
    RN = rows @ N
    r0 = rhs - rows @ z0
    w = np.ones(2 * n)
    rcond = EPS * max(2 * n, RN.shape[1])
    z = z0.copy()
    X = np.empty((n, 3))
    depth = np.empty(n)
    A = np.empty_like(RN)
    b = np.empty(2 * n)
    for _ in range(iters + 1):
        for r in range(2 * n):
            for j in range(RN.shape[1]):
                A[r, j] = RN[r, j] * w[r]
            b[r] = r0[r] * w[r]
        y = _solve_ls(A, b, rcond)
        z = z0 + N @ y
        any_low = False
        for o in range(n):
            for i in range(3):
                acc = bx[o, i]
                for j in range(n_z):
                    acc += Mx[o, i, j] * z[j]
                X[o, i] = acc
            depth[o] = X[o, 0] * P[2, 0] + X[o, 1] * P[2, 1] + X[o, 2] * P[2, 2] + P[2, 3]
            if depth[o] <= 0.1:
                any_low = True
        if any_low:
            if n_cons > 0:
                return False, np.inf, 2 * n, pts, vin, vout, vst
            for o in range(n):
                depth[o] = max(depth[o], 1.0)
        for o in range(n):
            w[2 * o] = 1.0 / depth[o]
            w[2 * o + 1] = 1.0 / depth[o]
    rss = 0.0
    for o in range(n):
        u0 = X[o, 0] * P[0, 0] + X[o, 1] * P[0, 1] + X[o, 2] * P[0, 2] + P[0, 3]
        v0 = X[o, 0] * P[1, 0] + X[o, 1] * P[1, 1] + X[o, 2] * P[1, 2] + P[1, 3]
        w0 = X[o, 0] * P[2, 0] + X[o, 1] * P[2, 1] + X[o, 2] * P[2, 2] + P[2, 3]
        du = u0 / w0 - uv[o, 0]
        dv = v0 / w0 - uv[o, 1]
        rss += du * du + dv * dv
    for k in range(m):
        for i in range(3):
            pts[k, i] = Cp[k, i]
            vin[k, i] = Cv[k, i]
            vout[k, i] = Sv[k + 1, i]
            for j in range(n_z):
                pts[k, i] += CP[k, i, j] * z[j]
                vin[k, i] += CV[k, i, j] * z[j]
                vout[k, i] += SV[k + 1, i, j] * z[j]
    for s2 in range(m + 1):
        for i in range(3):
            vst[s2, i] = Sv[s2, i]
            for j in range(n_z):
                vst[s2, i] += SV[s2, i, j] * z[j]
    return True, rss, 2 * n, pts, vin, vout, vst


@njit(cache=True)
def _mean_speed(vs, c, d, g):
    """Media de Simpson (1·|v(0)| + 4·|v(d/2)| + 1·|v(d)|)/6 de la rapidez del tramo, con v(τ) = v_s·e^{−cτ} − g·ẑ·E1."""
    tot = 0.0
    for q in range(3):
        tau = 0.0 if q == 0 else (0.5 * d if q == 1 else d)
        e1, _e2, ex = _e12(c, tau)
        vx = vs[0] * ex
        vy = vs[1] * ex
        vz = vs[2] * ex - g * e1
        tot += (4.0 if q == 1 else 1.0) * np.sqrt(vx * vx + vy * vy + vz * vz)
    return tot / 6.0


@njit(cache=True)
def fit_chain_drag_kernel(P, t, uv, ct, caxis, cval, ckap, iters, g, kdrag, outer):
    """Ajuste de la cadena con arrastre CONOCIDO k = `kdrag` linealizado por tramo (T-027, ADR-028).

    c⁰ = 0 (gravedad sola, con sus `iters` reponderaciones); tras cada ajuste, para cada tramo, ŝ = media de
    Simpson de |v| con el estado ajustado y la c usada, y se reajusta con c = k·ŝ (`outer` reajustes). Sin
    incógnitas nuevas. Devuelve (ok, rss, n_filas, puntos, v_in, v_out, cseg (m+1,)) con la c USADA en el
    último ajuste; si algún ajuste falla, ok = False."""
    n = t.shape[0]
    m = ct.shape[0]
    cseg = np.zeros(m + 1)
    ok, rss, nr, pts, vin, vout, vst = _fit_chain_c(P, t, uv, ct, caxis, cval, ckap, iters, g, cseg)
    if not ok:
        return False, np.inf, 2 * n, pts, vin, vout, cseg
    for _ in range(outer):
        cnew = np.empty(m + 1)
        for s in range(m + 1):
            t0 = t[0] if s == 0 else ct[s - 1]
            t1 = ct[s] if s < m else t[n - 1]
            cnew[s] = kdrag * _mean_speed(vst[s], cseg[s], max(t1 - t0, 0.0), g)
        cseg = cnew
        ok, rss, nr, pts, vin, vout, vst = _fit_chain_c(P, t, uv, ct, caxis, cval, ckap, iters, g, cseg)
        if not ok:
            return False, np.inf, 2 * n, pts, vin, vout, cseg
    return True, rss, nr, pts, vin, vout, cseg
