p='eval/paper_fig1v2.py'; s=open(p).read()
a='''    E = 420; R = PR.Clean(m, E, E); d.qpos[:] = Z["now"]; mujoco.mj_forward(m, d); hand = d.site_xpos[0].copy(); o = d.xpos[ob].copy()
    camE = PR.camera(o + np.array([0.012, 0.0, 0.0]), SC["cam_e"][2], SC["cam_e"][0], SC["cam_e"][1]); out["close"] = R(d, camE)
    pts = np.array([o, o + Z["a"][1, :3] - hand, o + Z["out"][1, :3] - hand]); out["close_px"] = project(pts, camE, E, E, fov)
    out["move_mm"] = {k: [round(float(v) * 1000, 1) for v in Z[k][1, :3] - hand] for k in ("a", "out")}; R.close(); sim.close()'''
assert a in s, "geom"
s=s.replace(a,'''    d.qpos[:] = Z["now"]; mujoco.mj_forward(m, d); hand = d.site_xpos[0].copy(); o = d.xpos[ob].copy()

    def side(body):                                       # outline of a body's box geoms in the side view (x, z), mm relative to the held block
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body); polys = []
        for g in (g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX):
            c, Rg, h = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
            pts = np.array([c + Rg @ (h * (2 * np.array(ix) - 1)) for ix in np.ndindex(2, 2, 2)])
            polys.append(hull((pts[:, [0, 2]] - o[[0, 2]]) * 1000))
        return polys
    out["side"] = {"obj": side("obj"), "nb": side("n0"), "table": (P.TABLE_Z - o[2]) * 1000,
                   "pol": (Z["a"][1, [0, 2]] - hand[[0, 2]]) * 1000, "edit": (Z["out"][1, [0, 2]] - hand[[0, 2]]) * 1000}
    out["move_mm"] = {k: [round(float(v) * 1000, 1) for v in Z[k][1, :3] - hand] for k in ("a", "out")}; sim.close()''')
s=s.replace('''def crop(im,''','''def hull(p):
    """2-D convex hull (monotone chain), counter-clockwise"""
    p = sorted(map(tuple, np.round(p, 6)))

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (q[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(q)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def crop(im,''',1)
i=s.index('    # the edit, close up'); j=s.index('    fig.text(ex + ew / 2, by + gh + 0.018, "edit the move"')
s=s[:i]+'''    # the edit, to scale in a side view: the held block now (solid), after the policy's move and after the edit (dashed)
    from matplotlib.patches import Polygon
    G = Rr["side"]; a_ = fig.add_axes([ex, by + 0.005, ew, gh + 0.01]); a_.set_aspect("equal"); a_.axis("off")
    a_.plot([-30, 62], [G["table"]] * 2, color=INK2, lw=0.9)
    for q in G["nb"]:
        a_.add_patch(Polygon(q, closed=True, fc="#b9895a", ec=INK, lw=0.6))
    for q in G["obj"]:
        a_.add_patch(Polygon(q, closed=True, fc=RED, ec=INK, lw=0.6, alpha=0.9))
        for k, col in (("pol", RED), ("edit", GREEN)):
            a_.add_patch(Polygon(q + G[k], closed=True, fc="none", ec=col, lw=1.0, ls=(0, (2.2, 1.4))))
    c0 = np.mean(G["obj"][0], 0)
    for k, col in (("pol", RED), ("edit", GREEN)):
        a_.annotate("", xy=c0 + G[k], xytext=c0, arrowprops=dict(arrowstyle="-|>", color=col, lw=1.3, mutation_scale=7), zorder=6)
    a_.text(c0[0] + G["pol"][0] + 3, c0[1] + G["pol"][1] - 30, "$a_\\\\pi$", color=RED, fontsize=6.6, fontweight="bold", ha="left", va="top")
    a_.text(c0[0] + G["edit"][0] - 16, c0[1] + G["edit"][1] + 34, "edit", color=GREEN, fontsize=6.6, fontweight="bold", ha="right", va="bottom")
    a_.plot([-26, -16], [G["table"] - 6] * 2, color=INK, lw=1.2); a_.text(-21, G["table"] - 8, "10 mm", fontsize=5.2, color=INK2, ha="center", va="top")
    a_.set_xlim(-30, 62); a_.set_ylim(G["table"] - 14, 52)
'''+s[j:]
open(p,'w').write(s); print("patched")
