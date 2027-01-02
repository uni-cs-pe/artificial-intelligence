"""Una regla para todo el grupo: si hay más variables que valores, no hay que buscar."""

from channels import interference, largest_clique, shelters
from csp import CSP, ac3, coloring
from mundo import load_pisco


def crowded(domains: dict, group) -> bool:
    """¿El grupo, que tiene que ser todo distinto, suma menos valores que variables?"""
    return len({a for x in group for a in domains[x]}) < len(group)


def radio(channels: int) -> CSP:
    city = load_pisco()
    nodes = shelters(city)
    return coloring(nodes, interference(city, nodes), range(1, channels + 1))


if __name__ == "__main__":
    city = load_pisco()
    nodes = shelters(city)
    size = largest_clique(nodes, interference(city, nodes))  # todas empiezan con los mismos canales
    for channels in (12, 13):
        domains, revisions = ac3(radio(channels))
        lost = sum(channels - len(d) for d in domains.values())
        print(f"Con {channels} canales: AC-3 revisa {revisions} arcos y quita {lost} valores; "
              f"{size} variables, {channels} valores: {'no hay solución' if size > channels else 'no se descarta'}")
