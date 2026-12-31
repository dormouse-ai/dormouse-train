#!/usr/bin/env python3
"""Abstract reasoning puzzle prototype: rule induction vs memorization.

Deterministic programmatic generators (1D/2D/3D/graph), small decoder-only
transformer (d256, 4 layers), plain vs input-echo scratchpad arms, copy/mode
baselines. CPU only. No src/ imports.

Tokenization (see research/ABSTRACT-PUZZLES.md):
  seq = BOS input SEP output EOS                     (plain)
  seq = BOS input SEP input SEP output EOS           (scratchpad = input echo)
  colors/digits C0..C9, NL=row sep, LAYER=3D layer sep, AXZ/AXY/AXX=axis,
  S/E=segment brackets, Q=masked AP term, R2..R4=repeat count,
  M=marker cell, DR=move-right, P0..P15=goal position, Ni/COLON/COMMA=graph.
  3D: AX<axis> (LAYER row NL row ...)+   layers along z, rows along y, cols x.
"""
import argparse, json, math, random, time
from collections import Counter, deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- vocab ----------------
SPECIALS = ["PAD","BOS","SEP","EOS","NL","LAYER","AXZ","AXY","AXX","COLON","COMMA",
            "S","E","Q","M","DR","R2","R3","R4"]
VOCAB = SPECIALS + [f"C{i}" for i in range(10)] + [f"N{i}" for i in range(8)] + [f"P{i}" for i in range(16)] + ["OBJ","BG"] + [f"I{i}" for i in range(64)]
STOI = {t:i for i,t in enumerate(VOCAB)}
PAD, BOS, SEP, EOS = STOI["PAD"], STOI["BOS"], STOI["SEP"], STOI["EOS"]

def C(v): return f"C{int(v)}"
def grid_tokens(g):  # list of rows of ints -> tokens row-major, NL between
    out=[]
    for r,row in enumerate(g):
        if r: out.append("NL")
        out += [C(v) for v in row]
    return out
def grid_tokens_tok(g):  # rows of token strings already
    out=[]
    for r,row in enumerate(g):
        if r: out.append("NL")
        out += list(row)
    return out
def vol_tokens(vol, axis):  # vol[z][y][x] ints
    out=[axis]
    for z,layer in enumerate(vol):
        if z: out.append("LAYER")
        out += grid_tokens(layer) if z==0 else ["LAYER"]+grid_tokens(layer) if False else []
        # simpler below rebuilt
    out=[axis]
    for z,layer in enumerate(vol):
        out.append("LAYER"); out += grid_tokens(layer)
    return out

# ---------------- generators: (inp_tokens, out_tokens) ----------------
def gen_a(rng):  # mirror/reverse segment 1D
    L=rng.randint(8,13); vals=[rng.randint(0,5) for _ in range(L)]
    if rng.random()<0.2: l,r=0,L
    else:
        l=rng.randint(0,L-3); r=min(L,l+rng.randint(2,5))
    inp=[C(v) for v in vals[:l]]+["S"]+[C(v) for v in vals[l:r]]+["E"]+[C(v) for v in vals[r:]]
    out_vals=vals[:l]+vals[l:r][::-1]+vals[r:]
    return inp,[C(v) for v in out_vals]

def gen_b(rng):  # arithmetic progression completion
    while True:
        L=rng.choice([9,11,13]); s=rng.randint(0,5); d=rng.choice([-1,1,2])
        vals=[s+i*d for i in range(L)]
        if all(0<=v<=9 for v in vals): break
    masked=set(rng.sample(range(L),rng.randint(2,3)))
    inp=["Q" if i in masked else C(v) for i,v in enumerate(vals)]
    return inp,[C(v) for v in vals]

def gen_c(rng):  # copy-count pattern
    plen=rng.randint(2,3); pat=[rng.randint(0,5) for _ in range(plen)]
    k=rng.randint(2,4); pre=[rng.randint(0,5) for _ in range(rng.randint(0,2))]
    inp=[C(v) for v in pre]+["S"]+[C(v) for v in pat]+["E",f"R{k}"]
    return inp,[C(v) for v in (pre+pat*k)]

def gen_d(rng):  # HELDOUT move marker to position (swap)
    L=rng.randint(8,12); vals=[rng.randint(0,3) for _ in range(L)]
    p=rng.randrange(L); t=rng.choice([i for i in range(L) if i!=p])
    inp=[C(v) for v in vals]; inp[p]="M"; inp=inp+[f"P{t}"]
    out=list(inp[:-1]); out[p],out[t]=out[t],out[p]
    return inp,out

def rand_grid(rng,H,W,p=0.18,hi=5):
    return [[rng.randint(1,hi) if rng.random()<p else 0 for _ in range(W)] for _ in range(H)]

def gen_e(rng):  # gravity down 2D
    H=rng.randint(4,6); W=rng.randint(4,6); g=rand_grid(rng,H,W,rng.uniform(0.12,0.25))
    out=[[0]*W for _ in range(H)]
    for x in range(W):
        col=[g[y][x] for y in range(H) if g[y][x]!=0]
        for i,v in enumerate(col): out[H-len(col)+i][x]=v
    return grid_tokens(g),grid_tokens(out)

def gen_f(rng):  # fill enclosed holes with C8
    H=rng.randint(5,6); W=rng.randint(5,6)
    g=[[0]*W for _ in range(H)]; out=None
    h=rng.randint(2,min(3,H-3)); w=rng.randint(2,min(3,W-3))
    top=rng.randint(1,H-h-2); left=rng.randint(1,W-w-2); col=rng.choice([1,2,3,4,5,6])
    for y in range(top,top+h+2):
        for x in range(left,left+w+2):
            if y in (top,top+h+1) or x in (left,left+w+1): g[y][x]=col
    if rng.random()<0.5:  # decoy outside, not enclosed
        y=rng.choice([0,H-1]); x=rng.randrange(W); g[y][x]=rng.randint(1,5)
    out=[row[:] for row in g]
    for y in range(top+1,top+h+1):
        for x in range(left+1,left+w+1): out[y][x]=8
    return grid_tokens(g),grid_tokens(out)

def gen_g(rng):  # HELDOUT move object right until obstacle/wall
    H=rng.randint(4,6); W=rng.randint(4,6); r=rng.randrange(H)
    g=[[0]*W for _ in range(H)]; g[r][0]=3
    obs=None
    if W>3 and rng.random()<0.7:
        obs=rng.randint(2,W-1); g[r][obs]=6
    target=(obs-1) if obs is not None else W-1
    if target<=0: target=1
    out=[row[:] for row in g]; out[r][0]=0; out[r][target]=3
    return ["DR"]+grid_tokens(g),grid_tokens(out)

def gen_h(rng):  # HELDOUT complete symmetry (mirror left->right)
    H=rng.randint(4,5); W=rng.choice([4,6]); hw=W//2
    g=[[0]*W for _ in range(H)]; out=[[0]*W for _ in range(H)]
    for y in range(H):
        for x in range(hw):
            v=rng.randint(1,5) if rng.random()<0.65 else 0; g[y][x]=v; out[y][x]=v; out[y][W-1-x]=v
    return grid_tokens(g),grid_tokens(out)

def gen_i(rng):  # HELDOUT recolor objects by size rank (largest=C1...)
    while True:
        H=rng.randint(5,6); W=rng.randint(5,6); objs=[]; used=set(); ok=True
        sizes=rng.sample([2,3,4,6],3) if rng.random()<0.5 else rng.sample([1,2,3,5],3)
        cols=rng.sample([2,3,4,5,6],3)
        for sz,col in zip(sizes,cols):
            placed=False
            for _ in range(50):
                h=1 if sz<=3 else 2; w=sz//h if sz%h==0 else sz
                if h==1: w=sz
                y=rng.randint(0,H-h); x=rng.randint(0,W-w)
                cells={(y+dy,x+dx) for dy in range(h) for dx in range(w)}
                if cells & used: continue
                used|=cells; objs.append((cells,col,sz)); placed=True; break
            if not placed: ok=False; break
        if ok: break
    g=[[0]*W for _ in range(H)]; out=[[0]*W for _ in range(H)]
    rank={sz:i+1 for i,sz in enumerate(sorted(sizes,reverse=True))}
    for cells,col,sz in objs:
        for (y,x) in cells: g[y][x]=col; out[y][x]=rank[sz]
    return grid_tokens(g),grid_tokens(out)

def vol_gravity_z(rng,axis="AXZ"):
    dz=dy=dx=3
    vol=[[[rng.randint(1,4) if rng.random()<0.22 else 0 for _ in range(dx)] for _ in range(dy)] for _ in range(dz)]
    out=[[[0]*dx for _ in range(dy)] for _ in range(dz)]
    for y in range(dy):
        for x in range(dx):
            col=[vol[z][y][x] for z in range(dz) if vol[z][y][x]!=0]
            for i,v in enumerate(col): out[dz-len(col)+i][y][x]=v
    return vol_tokens(vol,axis),vol_tokens(out,axis)

def gen_j(rng): return vol_gravity_z(rng,"AXZ")

def gen_grav3d_y(rng):  # TRANSFER: gravity along y in 3D (axis AXY)
    dz=dy=dx=3
    vol=[[[rng.randint(1,4) if rng.random()<0.22 else 0 for _ in range(dx)] for _ in range(dy)] for _ in range(dz)]
    out=[[[0]*dx for _ in range(dy)] for _ in range(dz)]
    for z in range(dz):
        for x in range(dx):
            col=[vol[z][y][x] for y in range(dy) if vol[z][y][x]!=0]
            for i,v in enumerate(col): out[z][dy-len(col)+i][x]=v
    return vol_tokens(vol,"AXY"),vol_tokens(out,"AXY")

def gen_k(rng):  # HELDOUT slice symmetry: mirror x0 plane to x2
    dz=dy=dx=3
    vol=[[[0]*dx for _ in range(dy)] for _ in range(dz)]
    out=[[[0]*dx for _ in range(dy)] for _ in range(dz)]
    for z in range(dz):
        for y in range(dy):
            v0=rng.randint(1,4) if rng.random()<0.5 else 0
            v1=rng.randint(1,4) if rng.random()<0.4 else 0
            vol[z][y][0]=v0; vol[z][y][1]=v1; vol[z][y][2]=0
            out[z][y][0]=v0; out[z][y][1]=v1; out[z][y][2]=v0
    return vol_tokens(vol,"AXX"),vol_tokens(out,"AXX")

def gen_l(rng):  # BFS layer coloring from node 0
    n=rng.randint(5,7); adj=[set() for _ in range(n)]
    for i in range(1,n):
        p=rng.randrange(i); adj[i].add(p); adj[p].add(i)
    for i in range(n):
        for j in range(i+1,n):
            if rng.random()<0.12: adj[i].add(j); adj[j].add(i)
    dist=[-1]*n; dist[0]=0; dq=deque([0])
    while dq:
        u=dq.popleft()
        for v in adj[u]:
            if dist[v]<0: dist[v]=dist[u]+1; dq.append(v)
    inp=[]
    for i in range(n):
        if i: inp.append("NL")
        inp.append(f"N{i}"); inp.append("COLON")
        for k,v in enumerate(sorted(adj[i])):
            if k: inp.append("COMMA")
            inp.append(f"N{v}")
    return inp,[C(d) for d in dist]

def gen_mirror2d(rng):  # TRANSFER: flip each row left-right (no markers)
    H=rng.randint(4,5); W=rng.randint(4,5); g=rand_grid(rng,H,W,0.35)
    return grid_tokens(g),grid_tokens([row[::-1] for row in g])

FAMILIES={
 "a_revseg":gen_a,"b_ap":gen_b,"c_copycount":gen_c,"d_movemarker":gen_d,
 "e_grav2d":gen_e,"f_holes":gen_f,"g_moveobj":gen_g,"h_symmetry":gen_h,
 "i_sizerank":gen_i,"j_grav3d":gen_j,"k_slicesym":gen_k,"l_bfs":gen_l,
 "t_grav3d_y":gen_grav3d_y,"t_mirror2d":gen_mirror2d,
}
TRAIN_FAMS=["a_revseg","b_ap","c_copycount","e_grav2d","f_holes","j_grav3d","l_bfs"]
HELDOUT_FAMS=["d_movemarker","g_moveobj","h_symmetry","i_sizerank","k_slicesym"]
TRANSFER_FAMS=["t_grav3d_y","t_mirror2d"]

# ---------------- object-token interface (2D/3D grid families only) ----------------
GRID2D_FAMS={"e_grav2d","f_holes","g_moveobj","h_symmetry","i_sizerank","t_mirror2d"}
GRID3D_FAMS={"j_grav3d","t_grav3d_y","k_slicesym"}
GRID_FAMS=GRID2D_FAMS|GRID3D_FAMS
AXTOKS={"AXZ","AXY","AXX"}

def _split_on(toks,sep):
    parts=[[]]
    for t in toks:
        if t==sep: parts.append([])
        else: parts[-1].append(t)
    return [x for x in parts if x]

def parse_grid(toks):
    """-> (is3d, prefix_tokens, grid2d|vol3d of ints). Handles DR / AX* prefixes."""
    toks=list(toks); prefix=[]
    if toks and toks[0] in AXTOKS: prefix=[toks[0]]; toks=toks[1:]
    elif toks and toks[0]=="DR": prefix=["DR"]; toks=toks[1:]
    if "LAYER" in toks:
        layers=[]
        for lay in _split_on(toks,"LAYER"):
            rows=[[int(t[1:]) for t in row] for row in _split_on(lay,"NL")]
            layers.append(rows)
        return True,prefix,layers
    rows=[[int(t[1:]) for t in row] for row in _split_on(toks,"NL")]
    return False,prefix,rows

def find_components(grid,is3d):
    """4-conn (2D) / 6-conn (3D) same-colour nonzero components. Canonical order:
    sort objects by anchor cell (lex smallest), then colour. Cells sorted lex."""
    objs=[]
    if not is3d:
        H=len(grid); W=len(grid[0]) if H else 0; seen=[[False]*W for _ in range(H)]
        for y in range(H):
            for x in range(W):
                c=grid[y][x]
                if c==0 or seen[y][x]: continue
                stack=[(y,x)]; seen[y][x]=True; cells=[]
                while stack:
                    cy,cx=stack.pop(); cells.append((cy,cx))
                    for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
                        ny,nx=cy+dy,cx+dx
                        if 0<=ny<H and 0<=nx<W and not seen[ny][nx] and grid[ny][nx]==c:
                            seen[ny][nx]=True; stack.append((ny,nx))
                objs.append((c,sorted(cells)))
    else:
        D=len(grid); H=len(grid[0]) if D else 0; W=len(grid[0][0]) if H else 0
        seen=set()
        for z in range(D):
            for y in range(H):
                for x in range(W):
                    c=grid[z][y][x]
                    if c==0 or (z,y,x) in seen: continue
                    stack=[(z,y,x)]; seen.add((z,y,x)); cells=[]
                    while stack:
                        cz,cy,cx=stack.pop(); cells.append((cz,cy,cx))
                        for dz,dy,dx in ((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)):
                            nz,ny,nx=cz+dz,cy+dy,cx+dx
                            if 0<=nz<D and 0<=ny<H and 0<=nx<W and (nz,ny,nx) not in seen and grid[nz][ny][nx]==c:
                                seen.add((nz,ny,nx)); stack.append((nz,ny,nx))
                    objs.append((c,sorted(cells)))
    objs.sort(key=lambda oc:(oc[1][0],oc[0]))
    return objs

def _encode_obj_list(objs,is3d,prefix,bgcount):
    nd=3 if is3d else 2
    out=list(prefix)
    for col,cells in objs:
        origin=tuple(min(c[i] for c in cells) for i in range(nd))
        spans=tuple(max(c[i] for c in cells)-origin[i]+1 for i in range(nd))
        out+=["OBJ",C(col),f"I{len(cells)}"]+[f"I{v}" for v in origin]+[f"I{v}" for v in spans]
        for cell in sorted(cells):
            out+=[f"I{cell[i]-origin[i]}" for i in range(nd)]
    out+=["BG",f"I{bgcount}"]
    return out

def encode_objects(grid,is3d,prefix):
    """OBJ Ccol Isize Iorigin([z]yx) Ibboxsize([z]yx) per-cell deltas(rel bbox origin, sorted) ... BG Icount"""
    objs=find_components(grid,is3d)
    if is3d: total=sum(len(l) for l in grid)*len(grid[0][0])
    else: total=sum(len(r) for r in grid)
    nz=sum(len(cells) for _,cells in objs)
    return _encode_obj_list(objs,is3d,prefix,total-nz)

def match_objects(in_objs,out_objs):
    """Greedy nearest-anchor matching. Pair sort key: (manhattan anchor distance,
    output colour, input colour, |size_out-size_in|, output anchor, input anchor);
    assign in ascending order skipping already-matched objects. No distance threshold.
    Returns (dict input_idx->output_idx, set matched output idx)."""
    pairs=[]
    for oi,(icol,icells) in enumerate(in_objs):
        for oj,(ocol,ocells) in enumerate(out_objs):
            ia,oa=icells[0],ocells[0]
            dist=sum(abs(a-b) for a,b in zip(ia,oa))
            pairs.append((dist,ocol,icol,abs(len(ocells)-len(icells)),oa,ia,oi,oj))
    pairs.sort(); match={}; used=set()
    for dist,ocol,icol,sd,oa,ia,oi,oj in pairs:
        if oi not in match and oj not in used: match[oi]=oj; used.add(oj)
    return match,used

def ord_output_order(in_objs,out_objs):
    """Output indices in correspondence order: matched outputs in their input object's
    slot order (disappeared inputs emit nothing), then unmatched (new) outputs appended
    in canonical anchor order (out_objs is already anchor-sorted)."""
    match,used=match_objects(in_objs,out_objs)
    return [match[i] for i in range(len(in_objs)) if i in match]+[j for j in range(len(out_objs)) if j not in used]

def convert_to_ord(inp_toks,out_toks):
    i3,ipr,igrid=parse_grid(inp_toks); o3,opr,ogrid=parse_grid(out_toks)
    in_objs=find_components(igrid,i3); out_objs=find_components(ogrid,o3)
    order=ord_output_order(in_objs,out_objs)
    ordered=[out_objs[j] for j in order]
    if o3: total=sum(len(l) for l in ogrid)*len(ogrid[0][0])
    else: total=sum(len(r) for r in ogrid)
    nz=sum(len(c) for _,c in out_objs)
    return _encode_obj_list(ordered,o3,opr,total-nz)

def flip_diagnostic(nseeds=200):
    """Per grid family: fraction of GT pairs where ORD order != anchor (canonical) order."""
    print("flip_rate (ORD order != anchor order):")
    anyflip={}
    for fam in sorted(GRID_FAMS):
        flips=0
        for seed in range(nseeds):
            rng=random.Random(seed); inp,out=FAMILIES[fam](rng)
            _,_,igrid=parse_grid(inp); o3,_,ogrid=parse_grid(out)
            in_objs=find_components(igrid,parse_grid(inp)[0]); out_objs=find_components(ogrid,o3)
            seq=ord_output_order(in_objs,out_objs)
            if seq!=list(range(len(out_objs))): flips+=1
        anyflip[fam]=flips/nseeds
        print(f"  {fam}: {flips/nseeds:.3f} ({flips}/{nseeds})")
    return anyflip

def convert_to_obj(toks):
    is3d,prefix,grid=parse_grid(toks)
    return encode_objects(grid,is3d,prefix)

def render_objects(pred_toks,dims,is3d,out_prefix):
    """Deterministic renderer. OVERLAP RULE: FIRST object wins (later overlapping /
    out-of-bounds cells are dropped). Background = complement (all unset cells 0).
    Malformed/truncated object headers stop parsing (remaining cells stay background)."""
    if is3d:
        D,H,W=dims; grid=[[[0]*W for _ in range(H)] for _ in range(D)]; nd=3
    else:
        H,W=dims; grid=[[0]*W for _ in range(H)]; nd=2
    toks=list(pred_toks); i=0; ok=True
    def _int(tok,pfx):
        return int(tok[1:]) if tok.startswith(pfx) and tok[1:].isdigit() else None
    while i<len(toks) and ok:
        t=toks[i]
        if t=="BG": i+=2; continue
        if t!="OBJ": i+=1; continue
        hdr=toks[i+1:i+2+1+2*nd]
        if len(hdr)<2+2*nd: break
        col=_int(hdr[0],"C"); size=_int(hdr[1],"I")
        origin=[_int(x,"I") for x in hdr[2:2+nd]]
        if col is None or size is None or any(v is None for v in origin) or size>4096: break
        i+=1+2+2*nd  # OBJ + header(color,size,origin,spans)
        for _ in range(size):
            dt=toks[i:i+nd]
            if len(dt)<nd: ok=False; break
            d=[_int(x,"I") for x in dt]; i+=nd
            if any(v is None for v in d): ok=False; break
            cell=tuple(origin[k]+d[k] for k in range(nd))
            if is3d:
                z,y,x=cell
                if 0<=z<D and 0<=y<H and 0<=x<W and grid[z][y][x]==0: grid[z][y][x]=col
            else:
                y,x=cell
                if 0<=y<H and 0<=x<W and grid[y][x]==0: grid[y][x]=col
    if is3d: return vol_tokens(grid,out_prefix[0] if out_prefix else "AXZ")
    return grid_tokens(grid)

def _grid_dims(is3d,prefix,grid):
    if is3d: return (len(grid),len(grid[0]),len(grid[0][0]))
    return (len(grid),len(grid[0]))

def parity_check(nseeds=200):
    bad=0; total=0; maxlen=0
    for fam in sorted(GRID_FAMS):
        for seed in range(nseeds):
            rng=random.Random(seed); inp,out=FAMILIES[fam](rng)
            for toks in (inp,out):
                total+=1
                is3d,prefix,grid=parse_grid(toks)
                enc=convert_to_obj(toks); maxlen=max(maxlen,len(enc))
                rendered=render_objects(enc,_grid_dims(is3d,prefix,grid),is3d,prefix)
                _,_,grid2=parse_grid(rendered)
                if grid2!=grid: bad+=1; print("PARITY FAIL obj",fam,seed)
            is3,pr,gr=parse_grid(out); enc=convert_to_ord(inp,out)
            _,_,gr2=parse_grid(render_objects(enc,_grid_dims(is3,pr,gr),is3,pr))
            total+=0
            if gr2!=gr: bad+=1; print("PARITY FAIL ord",fam,seed)
    print(f"parity: {total-bad}/{total} round-trips identity, max obj seq len={maxlen}")
    return bad==0


def make_example(fam,seed,arm,interface="cell"):
    rng=random.Random(seed); inp,out=FAMILIES[fam](rng)
    if interface=="obj" and fam in GRID_FAMS:
        inp=convert_to_obj(inp); out=convert_to_obj(out)
    elif interface=="ord" and fam in GRID_FAMS:
        inp,out=convert_to_obj(inp),convert_to_ord(inp,out)
    if arm=="plain": toks=["BOS"]+inp+["SEP"]+out+["EOS"]; prompt=["BOS"]+inp+["SEP"]
    else: toks=["BOS"]+inp+["SEP"]+inp+["SEP"]+out+["EOS"]; prompt=["BOS"]+inp+["SEP"]+inp+["SEP"]
    return toks,prompt,inp,out

def cell_positions(inp):
    pos={}; y=x=0
    for i,tok in enumerate(inp):
        if i==0 and tok in ("DR","AXZ","AXY","AXX"): continue
        if tok=="NL": y+=1; x=0; continue
        pos[(y,x)]=i+1; x+=1
    return pos

def rank_aux(inp):
    try: is3d,prefix,grid=parse_grid(inp)
    except Exception: return None
    if is3d: return None
    objs=find_components(grid,False)
    if not objs: return None
    sizes=[len(cells) for _,cells in objs]
    order=sorted(range(len(objs)),key=lambda k:-sizes[k])
    ranks=[0]*len(objs)
    for r,k in enumerate(order): ranks[k]=r
    targets=[(len(objs)-1)-r for r in ranks]
    posmap=cell_positions(inp)
    try: positions=[posmap[max(cells)] for _,cells in objs]
    except KeyError: return None
    return {"positions":positions,"sizes":sizes,"targets":targets}

def pointer_aux(inp,out=None):
    if not inp: return None
    cells=list(inp[:-1]) if inp[-1].startswith("P") and inp[-1][1:].isdigit() else list(inp)
    if cells.count("M")!=1: return None
    p=cells.index("M")
    if out and "M" in out: target=out.index("M")
    elif inp[-1].startswith("P") and inp[-1][1:].isdigit(): target=int(inp[-1][1:])
    else: return None
    return {"key_positions":[1+i for i in range(len(cells))],"sep_pos":len(inp)+1,"target":target,"p":p,"L":len(cells)}

def build_aux(fam,inp,out,rank_head=False,pointer_head=False):
    if rank_head and fam=="i_sizerank": return rank_aux(inp)
    if pointer_head and fam=="d_movemarker": return pointer_aux(inp,out)
    return None

def rank_assemble(inp,scores):
    try: is3d,prefix,grid=parse_grid(inp)
    except Exception: return None
    if is3d: return None
    objs=find_components(grid,False)
    if not objs: return None
    order=sorted(range(len(objs)),key=lambda k:(-float(scores[k]),objs[k][1][0],objs[k][0]))
    out=[row[:] for row in grid]
    for rank,k in enumerate(order):
        for (y,x) in objs[k][1]: out[y][x]=rank+1
    return grid_tokens(out)

def pointer_assemble(inp,i_star):
    cells=list(inp[:-1]) if inp and inp[-1].startswith("P") and inp[-1][1:].isdigit() else list(inp)
    if cells.count("M")!=1: return None
    p=cells.index("M")
    if not (0<=int(i_star)<len(cells)): return None
    cells[p],cells[int(i_star)]=cells[int(i_star)],cells[p]
    return cells

@torch.no_grad()
def rank_decode(model,inp):
    if getattr(model,"rank_head",None) is None: return None,None
    aux=rank_aux(inp)
    if aux is None: return None,None
    dev=next(model.parameters()).device
    prompt=encode(["BOS"]+list(inp)+["SEP"])
    arr=torch.tensor([prompt],dtype=torch.long,device=dev)
    was=model.training; model.eval()
    try:
        _,h=model(arr,return_hidden=True)
        scores=model.rank_head(h[0,aux["positions"]]).reshape(-1)
    finally:
        if was: model.train()
    sl=[float(s) for s in scores.detach().cpu()]; sizes=aux["sizes"]
    pc=pt=ties=0
    for a in range(len(sizes)):
        for b in range(a+1,len(sizes)):
            pt+=1
            if sl[a]==sl[b]: ties+=1
            if (sizes[a]>sizes[b] and sl[a]>sl[b]) or (sizes[b]>sizes[a] and sl[b]>sl[a]): pc+=1
    return rank_assemble(inp,sl),{"scores":sl,"pair_correct":pc,"pair_total":pt,"pair_acc":pc/pt if pt else 0.0,"tie_pairs":ties,"tie_rate":ties/pt if pt else 0.0}

@torch.no_grad()
def pointer_decode(model,inp):
    if getattr(model,"ptr_q",None) is None or getattr(model,"ptr_k",None) is None: return None,{"fallback":1}
    aux=pointer_aux(inp,None)
    if aux is None: return None,{"fallback":1}
    dev=next(model.parameters()).device
    prompt=encode(["BOS"]+list(inp)+["SEP"])
    arr=torch.tensor([prompt],dtype=torch.long,device=dev)
    was=model.training; model.eval()
    try:
        _,h=model(arr,return_hidden=True)
        q=model.ptr_q(h[0,aux["sep_pos"]]); K=model.ptr_k(h[0,aux["key_positions"]])
        lp=(K@q)/math.sqrt(K.shape[-1])
    finally:
        if was: model.train()
    i_star=int(torch.argmax(lp).item())
    diag={"i_star":i_star,"target":aux["target"],"p":aux["p"],"L":aux["L"],"correct":1.0 if i_star==aux["target"] else 0.0,"fallback":0}
    return pointer_assemble(inp,i_star),diag

def emission_parity(nseeds=200):
    rank_ok=ptr_ok=0
    for seed in range(nseeds):
        rng=random.Random(seed); inp,out=gen_i(rng); aux=rank_aux(inp)
        if aux is not None and rank_assemble(inp,[float(s) for s in aux["sizes"]])==out: rank_ok+=1
        else: print("EMISSION PARITY FAIL rank",seed)
        rng=random.Random(seed); inp,out=gen_d(rng); aux=pointer_aux(inp,out)
        if aux is not None and pointer_assemble(inp,aux["target"])==out: ptr_ok+=1
        else: print("EMISSION PARITY FAIL pointer",seed)
    print(f"emission-parity GT assembly: rank {rank_ok}/{nseeds} pointer {ptr_ok}/{nseeds}")
    torch.manual_seed(999); m_off=LM(len(VOCAB))
    torch.manual_seed(999); m_on=LM(len(VOCAB),rank_head=True,pointer_head=True)
    m_on.load_state_dict(m_off.state_dict(),strict=False)
    prompts=[]
    for fam in ("i_sizerank","d_movemarker"):
        for i in range(3):
            _,prompt,_,_=make_example(fam,900000+i*31,"plain"); prompts.append(encode(prompt))
    gen_off=generate(m_off,prompts,max_new=40,bs=48); gen_on=generate(m_on,prompts,max_new=40,bs=48)
    identity=(gen_off==gen_on)
    arr=torch.tensor([prompts[0]],dtype=torch.long)
    with torch.no_grad(): logits_equal=bool(torch.equal(m_off(arr),m_on(arr)))
    print(f"emission-parity flags-off identity: generate_identical={identity} logits_bitwise_equal={logits_equal} n_prompts={len(prompts)}")
    return rank_ok==nseeds and ptr_ok==nseeds and identity and logits_equal

# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__(); self.ln1=nn.LayerNorm(d); self.ln2=nn.LayerNorm(d)
        self.heads=heads; self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.mlp=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x,padmask,cache=None,use_cache=False):
        h=self.ln1(x); B,L,_=x.shape; nh=self.heads; hd=h.shape[-1]//nh
        qkv=self.qkv(h).view(B,L,3,nh,hd).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        if cache is not None:
            k=torch.cat([cache[0],k],dim=2); v=torch.cat([cache[1],v],dim=2); newcache=(k,v)
        else: newcache=(k,v)
        Lk=k.shape[2]; past=Lk-L
        qpos=torch.arange(past,past+L,device=x.device).unsqueeze(1); kpos=torch.arange(Lk,device=x.device).unsqueeze(0)
        mask=(kpos>qpos).unsqueeze(0).unsqueeze(0)
        if past==0: mask=mask|padmask.view(B,1,1,Lk)
        add=torch.zeros(B,1,L,Lk,device=x.device).masked_fill(mask,float('-inf'))
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=add)
        a=a.transpose(1,2).reshape(B,L,-1)
        x=x+self.out(a); x=x+self.mlp(self.ln2(x))
        return (x,newcache) if use_cache else x

class LM(nn.Module):
    def __init__(self,vocab,d=256,layers=4,heads=8,maxlen=512,rank_head=False,pointer_head=False):
        super().__init__(); self.emb=nn.Embedding(vocab,d,padding_idx=PAD); self.pos=nn.Embedding(maxlen,d)
        self.blocks=nn.ModuleList(Block(d,heads) for _ in range(layers)); self.ln=nn.LayerNorm(d); self.head=nn.Linear(d,vocab,bias=False)
        self.head.weight=self.emb.weight  # tied
        self.rank_head=nn.Linear(d,1) if rank_head else None
        self.ptr_q=nn.Linear(d,d,bias=False) if pointer_head else None
        self.ptr_k=nn.Linear(d,d,bias=False) if pointer_head else None
    def forward(self,ids,kv=None,pos_start=0,return_hidden=False):
        L=ids.shape[1]; x=self.emb(ids)+self.pos(torch.arange(pos_start,pos_start+L,device=ids.device).unsqueeze(0))
        padmask=(ids==PAD)
        if kv is None:
            for b in self.blocks: x=b(x,padmask)
        else:
            for i,b in enumerate(self.blocks):
                x,kv[i]=b(x,padmask,cache=kv[i],use_cache=True)
        h=self.ln(x); logits=self.head(h)
        return (logits,h) if return_hidden else logits

def encode(toks): return [STOI[t] for t in toks]

def make_batch(seqs,batch_idx,device="cpu"):
    rows=[seqs[i] for i in batch_idx]; m=max(len(r) for r in rows)
    arr=torch.full((len(rows),m),PAD,dtype=torch.long)
    for i,r in enumerate(rows): arr[i,:len(r)]=torch.tensor(r)
    return arr.to(device)

@torch.no_grad()
def generate(model,prompts,max_new=90,bs=64):
    """Greedy gen grouped by prompt length with KV cache (no padding). Same tokens as full-forward greedy."""
    model.eval(); dev=next(model.parameters()).device; preds=[None]*len(prompts)
    groups={}
    for idx,p in enumerate(prompts): groups.setdefault(len(p),[]).append(idx)
    for plen,idxs in groups.items():
        for s in range(0,len(idxs),bs):
            chunk=idxs[s:s+bs]
            arr=torch.tensor([prompts[i] for i in chunk],dtype=torch.long,device=dev)
            kv=[None]*len(model.blocks)
            logits=model(arr,kv=kv,pos_start=0)
            done=[False]*len(chunk); outs=[[] for _ in chunk]
            nxt=torch.argmax(logits[:,-1],dim=-1)  # (B,)
            for step in range(max_new):
                for r in range(len(chunk)):
                    if not done[r]:
                        t=int(nxt[r].item()); outs[r].append(t)
                        if t==EOS: done[r]=True
                if all(done) or step==max_new-1: break
                feed=torch.where(torch.tensor(done,device=dev).unsqueeze(1),torch.full_like(nxt.unsqueeze(1),EOS),nxt.unsqueeze(1))
                logits=model(feed,kv=kv,pos_start=plen+step)
                nxt=torch.argmax(logits[:,-1],dim=-1)
            for r,i in enumerate(chunk): preds[i]=outs[r]
    return preds

def parse_out(pred_ids,prompt_ids,arm,true_out_ids):
    # pred = generated after prompt; strip EOS; tokens after last SEP if any echo confusion
    toks=[VOCAB[i] for i in pred_ids if i!=EOS]
    if "SEP" in toks: toks=toks[len(toks)-1-toks[::-1].index("SEP")+1:]
    # plain prompt already ends at SEP, so a second SEP means empty; keep after last
    return toks

def score(pred_toks,true_out):
    exact=1.0 if pred_toks==true_out else 0.0
    if not true_out: cell=1.0
    else:
        m=min(len(pred_toks),len(true_out)); hits=sum(a==b for a,b in zip(pred_toks[:m],true_out[:m]))
        cell=hits/max(len(true_out),len(pred_toks))
    return exact,cell

# ---------------- training ----------------
def train_arm(arm,data,args,device=None,evalsets=None,cell_evalsets=None,aux_labels=None):
    seqs=[encode(t) for t,_,_,_ in data]
    device=device or args.device
    model=LM(len(VOCAB),rank_head=getattr(args,"rank_head",False),pointer_head=getattr(args,"pointer_head",False)).to(device); nparam=sum(p.numel() for p in model.parameters())
    eval_at=set(int(x) for x in args.eval_at.split(",") if x.strip()) if getattr(args,"eval_at","") else set()
    pointer_weight=float(getattr(args,"pointer_weight",1.0))
    curve={}
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.01)
    total=args.steps; warm=max(10,total//20)
    def lr_at(step):
        if step<warm: return args.lr*(step+1)/warm
        p=(step-warm)/max(1,total-warm); return args.lr*(0.1+0.9*0.5*(1+math.cos(math.pi*p)))
    rng=random.Random(1234)
    # length-bucketed batches (CPU padding waste -> ~2x) : shuffle, sort in windows, chunk, shuffle batch order
    order=list(range(len(seqs))); rng.shuffle(order); batches=[]
    W=args.batch*40
    for s in range(0,len(order),W):
        win=sorted(order[s:s+W],key=lambda i:len(seqs[i]))
        for b in range(0,len(win),args.batch): batches.append(win[b:b+args.batch])
    rng.shuffle(batches)
    model.train(); t0=time.time(); losses=[]; last_aux=0.0
    for step in range(total):
        for g in opt.param_groups: g["lr"]=lr_at(step)
        idx=batches[step%len(batches)]
        if step%len(batches)==0 and step>0: rng.shuffle(batches)
        arr=make_batch(seqs,idx,device=device)
        if aux_labels is not None:
            logits,h=model(arr,return_hidden=True)
        else:
            logits=model(arr); h=None
        loss=F.cross_entropy(logits[:,:-1].reshape(-1,len(VOCAB)),arr[:,1:].reshape(-1),ignore_index=PAD)
        last_aux=0.0
        if h is not None:
            rank_terms=[]; ptr_terms=[]
            for j,gi in enumerate(idx):
                payload=aux_labels[gi] if gi<len(aux_labels) else None
                if payload is None: continue
                if "positions" in payload and getattr(model,"rank_head",None) is not None:
                    s=model.rank_head(h[j,payload["positions"]]).reshape(-1)
                    sizes=payload["sizes"]; targets=torch.tensor(payload["targets"],dtype=s.dtype,device=s.device)
                    pair_terms=[F.softplus(-(s[a]-s[b])) for a in range(len(sizes)) for b in range(len(sizes)) if sizes[a]>sizes[b]]
                    l_pair=torch.stack(pair_terms).mean() if pair_terms else s.new_zeros(())
                    rank_terms.append(l_pair+0.5*torch.mean((s-targets)**2))
                elif "key_positions" in payload and getattr(model,"ptr_q",None) is not None:
                    q=model.ptr_q(h[j,payload["sep_pos"]]); K=model.ptr_k(h[j,payload["key_positions"]])
                    lp=(K@q)/math.sqrt(K.shape[-1])
                    ptr_terms.append(F.cross_entropy(lp.unsqueeze(0),torch.tensor([payload["target"]],device=lp.device)))
            aux_loss=None
            if rank_terms:
                t=torch.stack(rank_terms).mean(); aux_loss=t if aux_loss is None else aux_loss+t
            if ptr_terms:
                t=torch.stack(ptr_terms).mean()*pointer_weight; aux_loss=t if aux_loss is None else aux_loss+t
            if aux_loss is not None:
                loss=loss+aux_loss; last_aux=float(aux_loss.detach().item())
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(loss.item())
        if evalsets and (step+1) in eval_at and (step+1)<total:
            cres=evaluate(model,arm,evalsets,interface=getattr(args,"interface","cell"),cell_evalsets=cell_evalsets,rank_head=getattr(args,"rank_head",False),pointer_head=getattr(args,"pointer_head",False)); curve[step+1]=cres
            for fam in cres: print(f"  [{arm} curve@{step+1}] {fam}: exact={cres[fam]['exact']:.3f} cell={cres[fam]['cell']:.3f}",flush=True)
            model.train()
            if getattr(args,"save_curve_ckpts",False) and (step+1) in (1000,2000):
                out_path=Path(getattr(args,"out","runs/abstract_puzzles/results.json"))
                ckpt=out_path.parent/f"{out_path.stem}_step{step+1}.pt"
                out_path.parent.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),ckpt)
                print(f"  saved curve ckpt {ckpt}",flush=True)
        if (step+1)%100==0 or step==0:
            aux_str=f" aux={last_aux:.3f}" if aux_labels is not None else ""
            print(f"[{arm}] step {step+1}/{total} loss {sum(losses[-100:])/len(losses[-100:]):.3f}{aux_str} elapsed {time.time()-t0:.0f}s",flush=True)
    print(f"[{arm}] params={nparam} train_wall={time.time()-t0:.0f}s final_loss={sum(losses[-100:])/max(1,len(losses[-100:])):.3f}",flush=True)
    return model,nparam,curve

def evaluate(model,arm,evalsets,interface="cell",cell_evalsets=None,rank_head=False,pointer_head=False):
    res={}
    for fam,items in evalsets.items():
        if fam=="i_sizerank" and rank_head:
            ex=ce=pc=pt=tie_pairs=0; fb=0
            for _,prompt,inp,out in items:
                ptoks,diag=rank_decode(model,inp)
                if ptoks is None:
                    fb+=1
                    pid=generate(model,[encode(prompt)],max_new=len(out)+2,bs=1)[0]
                    ptoks=[VOCAB[i] for i in pid if i!=EOS]
                    if "SEP" in ptoks: ptoks=ptoks[len(ptoks)-1-ptoks[::-1].index("SEP")+1:]
                else:
                    pc+=diag["pair_correct"]; pt+=diag["pair_total"]; tie_pairs+=diag["tie_pairs"]
                e,c=score(ptoks,out); ex+=e; ce+=c
            res[fam]={"exact":ex/len(items),"cell":ce/len(items),"n":len(items),"rank_pair_acc":pc/pt if pt else 0.0,"rank_tie_rate":tie_pairs/pt if pt else 0.0,"fallbacks":fb}
            continue
        if fam=="d_movemarker" and pointer_head:
            ex=ce=acc=0.0; fb=0
            for _,prompt,inp,out in items:
                ptoks,diag=pointer_decode(model,inp)
                if ptoks is None:
                    fb+=1
                    pid=generate(model,[encode(prompt)],max_new=len(out)+2,bs=1)[0]
                    ptoks=[VOCAB[i] for i in pid if i!=EOS]
                    if "SEP" in ptoks: ptoks=ptoks[len(ptoks)-1-ptoks[::-1].index("SEP")+1:]
                else:
                    acc+=diag["correct"]
                e,c=score(ptoks,out); ex+=e; ce+=c
            res[fam]={"exact":ex/len(items),"cell":ce/len(items),"n":len(items),"pointer_acc":acc/len(items),"fallbacks":fb}
            continue
        prompts=[encode(p) for _,p,_,_ in items]; true=[o for _,_,_,o in items]
        pred_ids=generate(model,prompts,max_new=max(len(o) for o in true)+2,bs=48)
        ex=ce=0.0
        items_cell=cell_evalsets.get(fam) if (interface in ("obj","ord") and cell_evalsets) else None
        for j,(pid,tok) in enumerate(zip(pred_ids,true)):
            ptoks=[VOCAB[i] for i in pid if i!=EOS]
            if "SEP" in ptoks: ptoks=ptoks[len(ptoks)-1-ptoks[::-1].index("SEP")+1:]
            if items_cell is not None and fam in GRID_FAMS:
                cinp=items_cell[j][2]; cout=items_cell[j][3]
                is3d,prefix,grid=parse_grid(cinp)
                out_prefix=[cout[0]] if cout and cout[0] in AXTOKS else []
                ptoks=render_objects(ptoks,_grid_dims(is3d,prefix,grid),is3d,out_prefix)
                tok=cout
            e,c=score(ptoks,tok); ex+=e; ce+=c
        res[fam]={"exact":ex/len(items),"cell":ce/len(items),"n":len(items)}
    return res

def best_per_family(curve,steps=(1000,2000,5000)):
    avail=[s for s in steps if s in curve]
    if not avail: return {}
    out={}
    for fam in curve[avail[0]]:
        best_step=max(avail,key=lambda s:(curve[s][fam]["exact"],-s))
        out[fam]={**curve[best_step][fam],"step":best_step}
    return out

def baselines(evalsets,train_examples):
    # mode token per family from train output stats (for eval fams unseen: use their eval inputs? no: use global mode of their generators' OUTPUT-side stats from a separate seed sample of 200 -- stated floor, length-aware)
    mode={}
    for fam in evalsets:
        cnt=Counter()
        src=train_examples.get(fam)
        if src:
            for _,_,_,o in src: cnt.update(o)
        else:
            for i in range(200):
                _,_,_,o=make_example(fam,777000+i,"plain"); cnt.update(o)
        mode[fam]=cnt.most_common(1)[0][0]
    res={}
    for fam,items in evalsets.items():
        ce=cc=me=mc=0.0
        for _,_,inp,out in items:
            e,c=score(inp,out); ce+=e; cc+=c
            e2,c2=score([mode[fam]]*len(out),out); me+=e2; mc+=c2
        res[fam]={"copy_exact":ce/len(items),"copy_cell":cc/len(items),"mode_exact":me/len(items),"mode_cell":mc/len(items)}
    return res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=1000); ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--per-family",type=int,default=1800,help="train examples per train family")
    ap.add_argument("--eval-per-family",type=int,default=150)
    ap.add_argument("--lr",type=float,default=6e-4); ap.add_argument("--threads",type=int,default=8)
    ap.add_argument("--arms",default="plain,scratch"); ap.add_argument("--out",default="runs/abstract_puzzles/results.json")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    ap.add_argument("--interface",default="cell",choices=["cell","obj","ord"])
    ap.add_argument("--flip-diagnostic",action="store_true")
    ap.add_argument("--train-families",default="",help="comma list overriding TRAIN_FAMS for training data (eval unchanged)")
    ap.add_argument("--rank-head",action="store_true")
    ap.add_argument("--pointer-head",action="store_true")
    ap.add_argument("--pointer-weight",type=float,default=1.0)
    ap.add_argument("--save-curve-ckpts",action="store_true")
    ap.add_argument("--parity-check",action="store_true")
    ap.add_argument("--emission-parity",action="store_true")
    ap.add_argument("--eval-at",default="500,1000,2000,5000",help="comma steps for mid-training eval (final step uses post-train eval)")
    args=ap.parse_args()
    if args.flip_diagnostic:
        flip_diagnostic(); return
    if args.parity_check:
        ok=parity_check(); print("PARITY", "PASS" if ok else "FAIL"); return
    if args.emission_parity:
        ok=emission_parity(); print("EMISSION-PARITY", "PASS" if ok else "FAIL"); return
    if (args.rank_head or args.pointer_head) and (args.interface!="cell" or args.arms.split(",")!=["plain"]):
        ap.error("--rank-head/--pointer-head require --interface cell --arms plain")
    if args.pointer_weight<=0:
        ap.error("--pointer-weight must be > 0")
    torch.set_num_threads(args.threads); random.seed(args.seed); torch.manual_seed(args.seed)
    t_start=time.time()
    allfams=TRAIN_FAMS+HELDOUT_FAMS+TRANSFER_FAMS
    # underlying train examples (same seeds for both arms)
    train_cache={}
    for fam in TRAIN_FAMS:
        train_cache[fam]=[make_example(fam,args.seed*1000000+TRAIN_FAMS.index(fam)*10000+i*17,"plain") for i in range(args.per_family)]
    evalsets_plain={}
    for fi,fam in enumerate(allfams):
        evalsets_plain[fam]=[make_example(fam,900000+fi*100000+i*31,"plain") for i in range(args.eval_per_family)]
    lengths=[len(t[0]) for v in train_cache.values() for t in v]
    print(f"train N={len(lengths)} seq_len mean={sum(lengths)/len(lengths):.1f} max={max(lengths)} vocab={len(VOCAB)}",flush=True)
    base=baselines(evalsets_plain,{f:train_cache.get(f) for f in allfams})
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    results={"config":{"steps":args.steps,"batch":args.batch,"per_family":args.per_family,"eval_per_family":args.eval_per_family,
             "lr":args.lr,"threads":args.threads,"device":args.device,"interface":args.interface,"train_families":args.train_families,"eval_at":args.eval_at,"seed":args.seed,"rank_head":args.rank_head,"pointer_head":args.pointer_head,"pointer_weight":args.pointer_weight,"save_curve_ckpts":args.save_curve_ckpts,"vocab":VOCAB,"d":256,"layers":4,"heads":8},
             "baselines":base,"arms":{}}
    Path(args.out).write_text(json.dumps(results,indent=1))  # incremental: baselines survive a kill
    # train-mode token stats already in baselines
    for arm in args.arms.split(","):
        data=[]; aux_labels=[]
        train_fams=[f for f in args.train_families.split(",") if f] or TRAIN_FAMS
        for fam in train_fams:
            fidx=TRAIN_FAMS.index(fam) if fam in TRAIN_FAMS else 100+allfams.index(fam)
            for i in range(args.per_family):
                ex=make_example(fam,args.seed*1000000+fidx*10000+i*17,arm,interface=args.interface)
                data.append(ex); aux_labels.append(build_aux(fam,ex[2],ex[3],rank_head=args.rank_head,pointer_head=args.pointer_head))
        evalsets={}
        for fi,fam in enumerate(allfams):
            evalsets[fam]=[make_example(fam,900000+fi*100000+i*31,arm,interface=args.interface) for i in range(args.eval_per_family)]
        cell_evalsets=None
        if args.interface in ("obj","ord"):
            cell_evalsets={fam:[make_example(fam,900000+fi2*100000+i*31,arm) for i in range(args.eval_per_family)] for fi2,fam in enumerate(allfams)}
        model,nparam,curve=train_arm(arm,data,args,evalsets=evalsets,cell_evalsets=cell_evalsets,aux_labels=aux_labels)
        torch.save(model.state_dict(),f"runs/abstract_puzzles/{arm}.pt")
        t0=time.time(); res=evaluate(model,arm,evalsets,interface=args.interface,cell_evalsets=cell_evalsets,rank_head=args.rank_head,pointer_head=args.pointer_head); evwall=time.time()-t0
        curve[args.steps]=res
        best=best_per_family(curve)
        if args.save_curve_ckpts:
            out_path=Path(args.out); out_path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),out_path.parent/f"{out_path.stem}_step{args.steps}.pt")
        results["arms"][arm]={"params":nparam,"eval_wall_s":round(evwall,1),"device":args.device,"families":res,"best_per_family":best,"curve":{str(k):v for k,v in sorted(curve.items())}}
        torch.save(model.state_dict(),f"runs/abstract_puzzles/{arm}.pt")
        results["wall_s"]=round(time.time()-t_start,1); Path(args.out).write_text(json.dumps(results,indent=1))
        print(f"[{arm}] eval_wall={evwall:.0f}s total_elapsed={time.time()-t_start:.0f}s",flush=True)
        for fam in allfams: print(f"  {arm} {fam}: exact={res[fam]['exact']:.3f} cell={res[fam]['cell']:.3f}",flush=True)
        for fam in allfams:
            if fam in best: print(f"  {arm} BEST {fam}: step={best[fam]['step']} exact={best[fam]['exact']:.3f} cell={best[fam]['cell']:.3f}",flush=True)
    results["wall_s"]=round(time.time()-t_start,1); results["device"]=args.device.upper()
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(results,indent=1))
    print(f"Wrote {args.out} wall={results['wall_s']}s")

if __name__=="__main__": main()
