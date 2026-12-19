"""Derive every Marching Cubes case from six face contours. No imported tables."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from functools import lru_cache
from math import inf

corners=[tuple(int(bool(i & (1<<a))) for a in range(3)) for i in range(8)]
edges=[(i, i+(1<<a)) for a in range(3) for i in range(8) if not i & (1<<a)]
points=[tuple(x+y for x,y in zip(corners[i],corners[j])) for i,j in edges]
planes=[{e for e,p in enumerate(points) if p[d]==c} for d,c in product(range(3),(0,2))]
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return tuple(a[d-2]*b[d-1]-a[d-1]*b[d-2] for d in range(3))

def make(mask):
    hi=lambda i: (mask>>i)&1
    graph={e:[] for e,(a,b) in enumerate(edges) if hi(a)!=hi(b)}
    def connect(a,b):
        graph[a].append(b)
        graph[b].append(a)
    for plane in planes:
        active=plane & graph.keys()
        if len(active)==2: connect(*active)
        if len(active)==4:
            # On a checkerboard face isolate each wet corner. The decision
            # is invariant to the order in which adjacent cells visit it.
            for i in range(8):
                incident=[e for e in active if i in edges[e]]
                if hi(i) and incident: connect(*incident)
    assert all(len(n)==2 for n in graph.values())
    todo=set(graph)
    triangles=[]
    while todo:
        ring=[min(todo)]
        todo.remove(ring[0])
        while True:
            options=[e for e in graph[ring[-1]] if e in todo]
            if not options: break
            ring.append(options[0])
            todo.remove(ring[-1])
        assert ring[0] in graph[ring[-1]]
        @lru_cache(None)
        def best(i,j):
            if j<=i+1: return 0,[]
            if i!=0 or j!=len(ring)-1:
                if any({ring[i],ring[j]}<=face for face in planes): return inf,[]
            low=inf
            result=[]
            for k in range(i+1,j):
                tri=(ring[i],ring[k],ring[j])
                a,b,c=[points[e] for e in tri]
                n=cross(sub(b,a),sub(c,a))
                if dot(n,n)==0: continue
                s1,t1=best(i,k)
                s2,t2=best(k,j)
                cost=s1+s2+sum(dot(d,d)**2 for d in [sub(a,b),sub(b,c),sub(c,a)])
                if cost<low:
                    low=cost
                    result=[tri]+t1+t2
            return low,result
        cost,tris=best(0,len(ring)-1)
        assert cost<inf,(mask,ring)
        facing=0
        for tri in tris:
            a,b,c=[points[e] for e in tri]
            n=cross(sub(b,a),sub(c,a))
            for e in tri:
                facing+=n[e//4]*(2*hi(edges[e][0])-1)
        assert facing!=0,(mask,ring)
        triangles.extend(tri if facing>0 else tri[::-1] for tri in tris)
    used=Counter((t[i],t[i-1]) for t in triangles for i in range(3))
    assert all(n==1 for n in used.values())
    assert {(i,j) for i,j in used if not used[j,i]}|{(j,i) for i,j in used if not used[j,i]}=={(i,j) for i in graph for j in graph[i]}
    assert len(triangles)<=5,(mask,triangles)
    return triangles
def encode(tris):
    packed=len(tris)
    for i,tri in enumerate(tris):
        for j,e in enumerate(tri):
            packed |= e << (4+12*i+4*j)
    return f"uint2(0x{packed&0xffffffff:08x}u,0x{packed>>32:08x}u)"
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace the packed table in mesh.hlsl")
    args = parser.parse_args()
    shader = Path(__file__).resolve().parents[1] / "src" / "mesh.hlsl"
    cases = [make(mask) for mask in range(256)]
    table = ",\n".join("    " + ", ".join(map(encode, cases[i:i+4])) for i in range(0, 256, 4))
    text = shader.read_text(encoding="utf-8")
    marker = "static const uint2 cases[256] = {"
    a = text.index(marker) + len(marker)
    b = text.index("};", a)
    updated = text[:a] + "\n" + table + "\n" + text[b:]
    if text == updated:
        print("All 256 Marching Cubes cases match mesh.hlsl.")
    elif args.write:
        with shader.open("w", encoding="utf-8", newline="\n") as output:
            output.write(updated)
        print("Updated the packed table in mesh.hlsl.")
    else:
        raise SystemExit("Table mismatch. Run with --write to regenerate it.")


if __name__ == "__main__":
    main()
