"""
comparatie.py - Compara variantele gbest, lbest social si lbest geografic,
pe AMBELE functii de fitness.

Fiecare varianta este rulata de mai multe ori (PSO este stochastic, deci o
singura rulare nu spune mare lucru). Se afiseaza media, deviatia standard,
cel mai bun si cel mai slab rezultat, plus un grafic cu convergenta medie
pentru fiecare functie de fitness.
Rezultatele sunt bune pentru capitolul "Rezultate" din documentatie.

Rulare:
    python comparatie.py
"""

import statistics

import matplotlib.pyplot as plt

import problema_router as problema
from pso import PSO

NR_RULARI = 30
NR_PARTICULE = 20
NR_ITERATII = 60

VARIANTE = ["gbest", "lbest_social", "lbest_geografic"]


def compara(nume_fitness, functie_fitness, unitate, ax):
    """Ruleaza toate variantele pe o functie de fitness, afiseaza tabelul si deseneaza graficul."""
    print(f"\n===== Functia de fitness: {nume_fitness} =====")
    rezultate = {}      # varianta -> lista cu fitness-ul final al fiecarei rulari
    convergenta = {}    # varianta -> curba medie de convergenta

    for varianta in VARIANTE:
        finale = []
        curbe = []
        for rulare in range(NR_RULARI):
            pso = PSO(functie_fitness, problema.LIMITE_MIN, problema.LIMITE_MAX,
                      nr_particule=NR_PARTICULE, varianta=varianta, seed=rulare)
            pso.ruleaza(NR_ITERATII)
            finale.append(pso.gbest_fitness)
            curbe.append(pso.istoric_fitness)
        rezultate[varianta] = finale
        # media pe fiecare iteratie
        convergenta[varianta] = [statistics.mean(c[i] for c in curbe)
                                 for i in range(NR_ITERATII + 1)]
        print(f"  {varianta} gata.")

    # ---- tabel ----
    print(f"{NR_RULARI} rulari, {NR_PARTICULE} particule, {NR_ITERATII} iteratii "
          f"(valori in {unitate})")
    print(f"{'Varianta':<18}{'Media':>9}{'Dev.std':>9}{'Maxim':>9}{'Minim':>9}")
    for varianta, finale in rezultate.items():
        print(f"{varianta:<18}{statistics.mean(finale):>9.2f}"
              f"{statistics.stdev(finale):>9.2f}{max(finale):>9.2f}{min(finale):>9.2f}")

    # ---- grafic ----
    for varianta, curba in convergenta.items():
        ax.plot(curba, label=varianta)
    ax.set_xlabel("Iteratie")
    ax.set_ylabel(f"Cel mai bun fitness mediu ({unitate})")
    ax.set_title(nume_fitness)
    ax.legend()
    ax.grid(True)


def main():
    fig, axe = plt.subplots(1, len(problema.FUNCTII_FITNESS), figsize=(13, 5))
    for ax, (nume, (functie, unitate)) in zip(axe, problema.FUNCTII_FITNESS.items()):
        compara(nume, functie, unitate, ax)

    fig.suptitle(f"Convergenta medie pe {NR_RULARI} rulari")
    fig.tight_layout()
    fig.savefig("comparatie_convergenta.png", dpi=150)
    print("\nGraficul a fost salvat in comparatie_convergenta.png")
    plt.show()


if __name__ == "__main__":
    main()
