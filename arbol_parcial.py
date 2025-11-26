import heapq
from typing import Dict, List, Tuple, Optional, Set
import math

# Visualización opcional: detectar paquetes por separado y ofrecer instrucciones
_missing_graph_deps: List[str] = []
try:
    import networkx as nx
except Exception:
    nx = None  # type: ignore
    _missing_graph_deps.append("networkx")
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None  # type: ignore
    _missing_graph_deps.append("matplotlib")

HAS_GRAPH = len(_missing_graph_deps) == 0

def graph_install_instructions() -> str:
    """Devuelve la instrucción de pip para instalar los paquetes que faltan en el entorno actual."""
    if HAS_GRAPH:
        return ""
    # Recomendamos usar el intérprete activo
    return "python -m pip install " + " ".join(_missing_graph_deps)


def prim_step_by_step(adj: Dict[int, List[Tuple[int, float]]],
                      start: int = 0,
                      visualize: bool = False,
                      pause_seconds: float = 1.0,
                      save_path: Optional[str] = None) -> Tuple[List[Tuple[int,int,float]], float]:
    """
    Ejecuta Prim sobre el grafo dado en formato de lista de adyacencia.
    adj: diccionario {nodo: [(vecino, peso), ...], ...}
    start: nodo inicial
    visualize: si True intenta usar networkx para mostrar pasos (si está disponible)
    pause_seconds: segundos entre pasos visuales
    Devuelve: (lista_de_aristas_del_apm, costo_total)
    """

    n_nodes = len(adj)
    visited: Set[int] = set([start])
    apm_edges: List[Tuple[int,int,float]] = []
    total_cost = 0.0

    # Heap de aristas en la frontera: (peso, desde, hasta)
    heap: List[Tuple[float,int,int]] = []
    for v,w in adj[start]:
        heapq.heappush(heap, (w, start, v))

    step = 0

    if visualize:
        if not HAS_GRAPH:
            print("Visualización no disponible: faltan paquetes:", ", ".join(_missing_graph_deps))
            print("Instálelos con:", graph_install_instructions())
            visualize = False
        else:
            G = nx.Graph()
            for u, neighs in adj.items():
                for v,w in neighs:
                    G.add_edge(u, v, weight=w)
            pos = nx.spring_layout(G, seed=42)

    print(f"Inicio: nodo {start}")
    while heap and len(visited) < n_nodes:
        # Mostrar estado de la frontera (heap)
        step += 1
        print("\n" + "="*40)
        print(f"Paso {step}:")
        # Mostrar aristas candidatas en la frontera ordenadas por peso
        heap_snapshot = sorted(heap)
        cand_str = ", ".join([f"{a}->{b}({w})" for (w,a,b) in heap_snapshot])
        print("Aristas en frontera (peso, desde->hasta):", cand_str if cand_str else "[]")

        # Sacamos la arista mínima que lleva a un nodo no visitado
        w,u,v = heapq.heappop(heap)
        if v in visited:
            print(f"Arista {u}->{v}({w}) descartada porque {v} ya está en el árbol.")
            continue

        # Seleccionada
        print(f"Seleccionada: {u} -> {v} (peso {w})")
        apm_edges.append((u,v,w))
        total_cost += w
        visited.add(v)
        print("Árbol actual (aristas):", ["{}->{}({})".format(x,y,z) for x,y,z in apm_edges])
        print(f"Costo acumulado: {total_cost}")

        # Añadir nuevas aristas de frontier desde v
        for to, wt in adj[v]:
            if to not in visited:
                heapq.heappush(heap, (wt, v, to))
                print(f"  Considerando nueva arista en frontera: {v}->{to}({wt})")

        # Visualización paso a paso
        if visualize:
            plt.clf()
            nx.draw(G, pos, with_labels=True, node_color='lightgray')
            # dibujar todas las aristas con etiquetas
            labels = nx.get_edge_attributes(G, 'weight')
            nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)
            # resaltar aristas del APM
            if apm_edges:
                apm_G = nx.Graph()
                for a,b,wgt in apm_edges:
                    apm_G.add_edge(a,b)
                nx.draw_networkx_edges(G, pos, edgelist=apm_G.edges(), width=3)
            plt.title(f"Paso {step} - Seleccionada: {u}->{v}({w})")
            plt.pause(pause_seconds)

    print("\n" + "="*40)
    if len(visited) != n_nodes:
        print("Atención: el grafo no está conectado. No existe APM que cubra todos los nodos.")
    else:
        print("Algoritmo terminado.")
        print("Árbol Parcial Mínimo (aristas):", ["{}->{}({})".format(x,y,z) for x,y,z in apm_edges])
        print("Costo total APM:", total_cost)

    if visualize:
        if save_path:
            try:
                plt.savefig(save_path, bbox_inches='tight', dpi=200)
                print(f"Figura guardada en: {save_path}")
            except Exception as e:
                print(f"No se pudo guardar la figura en {save_path}: {e}")
        plt.show()
    return apm_edges, total_cost


def adj_matrix_to_adj_list(matrix: List[List[float]]) -> Dict[int, List[Tuple[int,float]]]:
    """Convierte una matriz de adyacencia (nxn con math.inf o 0 para no arista) a lista de adyacencia."""
    n = len(matrix)
    adj: Dict[int, List[Tuple[int,float]]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(n):
            w = matrix[i][j]
            if i != j and not math.isinf(w) and w != 0:
                adj[i].append((j, w))
    return adj


def example_run():
    """Ejemplo de uso con un grafo simple."""
    # Matriz de adyacencia: math.inf o 0 para ausencia (usamos math.inf)
    INF = math.inf
    mat = [
        [0, 2, INF, 6, INF],
        [2, 0, 3, 8, 5],
        [INF, 3, 0, INF, 7],
        [6, 8, INF, 0, 9],
        [INF, 5, 7, 9, 0]
    ]
    adj = adj_matrix_to_adj_list(mat)
    apm_edges, cost = prim_step_by_step(adj, start=0, visualize=False)
    return apm_edges, cost


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Simulador Prim - muestra paso a paso.")
    parser.add_argument("--visual", action="store_true", help="Intentar mostrar visualización (networkx + matplotlib).")
    parser.add_argument("--save", type=str, default="", help="Ruta (PNG) para guardar la figura final (opcional).")
    parser.add_argument("--start", type=int, default=0, help="Nodo inicial (por defecto 0).")
    args = parser.parse_args()

    # Ejemplo rápido al ejecutar desde terminal
    print("Ejecutando ejemplo de grafo (matriz predefinida).")
    apm_edges, cost = example_run()
    print("\nEjemplo - Resultado final:")
    print(apm_edges, cost)

    # Si el usuario pidió visualizar, rehacer con visual
    if args.visual:
        print("\nEjecutando nuevamente con visualización (si está disponible).")
        INF = math.inf
        mat = [
            [0, 2, INF, 6, INF],
            [2, 0, 3, 8, 5],
            [INF, 3, 0, INF, 7],
            [6, 8, INF, 0, 9],
            [INF, 5, 7, 9, 0]
        ]
        adj = adj_matrix_to_adj_list(mat)
        save_path = args.save if args.save else None
        prim_step_by_step(adj, start=args.start, visualize=True, pause_seconds=1.0, save_path=save_path)