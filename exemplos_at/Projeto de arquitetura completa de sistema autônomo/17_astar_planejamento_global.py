"""Exemplo 17 — A* em uma grade simplificada do campus."""
import heapq

grid=[
"..........",
".####.....",
"...#......",
"...#..##..",
"......#...",
"..##......",
"..........",
]
start=(0,0); goal=(6,9)
def h(a,b): return abs(a[0]-b[0])+abs(a[1]-b[1])
pq=[(h(start,goal),0,start)]
came={start:None}; cost={start:0}
while pq:
    _,g,current=heapq.heappop(pq)
    if current==goal: break
    for dr,dc in [(1,0),(-1,0),(0,1),(0,-1)]:
        nxt=(current[0]+dr,current[1]+dc)
        if not (0<=nxt[0]<len(grid) and 0<=nxt[1]<len(grid[0])): continue
        if grid[nxt[0]][nxt[1]]=="#": continue
        ng=g+1
        if nxt not in cost or ng<cost[nxt]:
            cost[nxt]=ng;came[nxt]=current;heapq.heappush(pq,(ng+h(nxt,goal),ng,nxt))
if goal not in came: print("Sem rota")
else:
    path=[];p=goal
    while p is not None: path.append(p);p=came[p]
    print("Rota A*:",list(reversed(path)))
