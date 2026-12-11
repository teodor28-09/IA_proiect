"""
interfata.py - Interfata grafica: animatia 2D a particulelor pe planul apartamentului.

Aici este DOAR partea de afisare. Algoritmul vine din pso.py,
iar problema (pereti, semnal, fitness) din problema_router.py.

Rulare:
    python interfata.py

In fereastra:
  - alegi functia de fitness (acoperire % / semnal minim)
  - alegi varianta (gbest / lbest social / lbest geografic)
  - setezi numarul de particule si de iteratii
  - apesi "Start"
  - stanga: particulele se misca pe planul apartamentului
            (fundalul arata cat de buna ar fi fiecare pozitie a routerului)
  - dreapta sus: evolutia celui mai bun fitness
  - dreapta jos: harta semnalului pentru cea mai buna pozitie gasita
"""

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, TextBox

import problema_router as problema
from pso import PSO, Parametri, Problema

VARIANTE = {
    "gbest": "gbest",
    "lbest social (inel)": "lbest_social",
    "lbest geografic": "lbest_geografic",
}


def deseneaza_pereti(ax):
    """Deseneaza conturul apartamentului si peretii interiori."""
    culori = {problema.BETON: "black", problema.CARAMIDA: "saddlebrown",
              problema.RIGIPS: "gray"}
    ax.plot([0, problema.LATIME, problema.LATIME, 0, 0],
            [0, 0, problema.INALTIME, problema.INALTIME, 0],
            color="black", linewidth=3)
    for (x1, y1), (x2, y2), atenuare in problema.PERETI:
        ax.plot([x1, x2], [y1, y2], color=culori.get(atenuare, "black"),
                linewidth=3 if atenuare >= problema.BETON else 2)


class Aplicatie:
    def __init__(self):
        self.harti_fundal = {}   # harta de fundal pentru fiecare functie de fitness (calculata o data)
        self.ruleaza = False

        self.fig = plt.figure(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title("PSO - amplasarea optima a routerului Wi-Fi")

        # zonele figurii
        self.ax_plan = self.fig.add_axes([0.04, 0.30, 0.55, 0.62])
        self.ax_conv = self.fig.add_axes([0.66, 0.58, 0.31, 0.34])
        self.ax_semnal = self.fig.add_axes([0.66, 0.12, 0.31, 0.36])

        # --- controale ---
        ax_fitness = self.fig.add_axes([0.03, 0.04, 0.14, 0.17])
        ax_fitness.set_title("Functia de fitness", fontsize=9)
        self.radio_fitness = RadioButtons(ax_fitness, list(problema.FUNCTII_FITNESS.keys()))
        # cand se schimba functia de fitness, redesenam fundalul
        self.radio_fitness.on_clicked(lambda _: self.deseneaza_plan_gol())

        ax_radio = self.fig.add_axes([0.18, 0.04, 0.14, 0.17])
        ax_radio.set_title("Varianta PSO", fontsize=9)
        self.radio = RadioButtons(ax_radio, list(VARIANTE.keys()))

        ax_part = self.fig.add_axes([0.40, 0.15, 0.05, 0.05])
        self.txt_particule = TextBox(ax_part, "Particule ", initial="20")
        ax_iter = self.fig.add_axes([0.40, 0.07, 0.05, 0.05])
        self.txt_iteratii = TextBox(ax_iter, "Iteratii ", initial="60")

        ax_start = self.fig.add_axes([0.47, 0.11, 0.06, 0.06])
        self.btn_start = Button(ax_start, "Start")
        self.btn_start.on_clicked(self.porneste)

        ax_stop = self.fig.add_axes([0.54, 0.11, 0.06, 0.06])
        self.btn_stop = Button(ax_stop, "Stop")
        self.btn_stop.on_clicked(self.opreste)

        self.deseneaza_plan_gol()
        plt.show()

    # ------------------------------------------------------------------
    def fitness_selectat(self):
        """Intoarce (nume, functie, unitate) pentru functia de fitness aleasa in interfata."""
        nume = self.radio_fitness.value_selected
        functie, unitate = problema.FUNCTII_FITNESS[nume]
        return nume, functie, unitate

    def deseneaza_plan_gol(self):
        nume, functie, unitate = self.fitness_selectat()
        if nume not in self.harti_fundal:
            print(f"Calculez harta de fundal pentru '{nume}' (cateva secunde)...")
            self.harti_fundal[nume] = problema.harta_fitness(functie, pas=0.5)

        ax = self.ax_plan
        ax.clear()
        ax.imshow(self.harti_fundal[nume], origin="lower", cmap="Greens", alpha=0.6,
                  extent=[0, problema.LATIME, 0, problema.INALTIME])
        deseneaza_pereti(ax)
        ax.set_xlim(-0.3, problema.LATIME + 0.3)
        ax.set_ylim(-0.3, problema.INALTIME + 0.3)
        ax.set_aspect("equal")
        ax.set_title("Planul apartamentului (verde inchis = pozitie buna pentru router)")

        self.ax_conv.clear()
        self.ax_conv.set_title("Cel mai bun fitness")
        self.ax_conv.set_xlabel("Iteratie")
        self.ax_conv.set_ylabel(nume)
        self.ax_conv.grid(True)

        self.ax_semnal.clear()
        self.ax_semnal.set_title("Semnal pentru cea mai buna pozitie")
        self.fig.canvas.draw_idle()

    def opreste(self, _event):
        self.ruleaza = False

    def porneste(self, _event):
        if self.ruleaza:
            return
        try:
            nr_particule = int(self.txt_particule.text)
            nr_iteratii = int(self.txt_iteratii.text)
        except ValueError:
            print("Numarul de particule si de iteratii trebuie sa fie intregi.")
            return

        varianta = VARIANTE[self.radio.value_selected]
        nume_fitness, functie_fitness, unitate = self.fitness_selectat()

        # ---- aici se creeaza algoritmul; interfata doar il apeleaza ----
        pso = PSO(Problema(functie_fitness, problema.DOMENII),
                  Parametri(numar_particule=nr_particule, numar_iteratii=nr_iteratii),
                  varianta=varianta)

        self.deseneaza_plan_gol()
        ax = self.ax_plan
        puncte = ax.scatter([], [], s=40, c="blue", edgecolors="white", zorder=5, label="particule")
        sageti = None
        cel_mai_bun = ax.scatter([], [], s=250, c="red", marker="*", edgecolors="black", zorder=6, label="optim social")
        ax.legend(loc="upper right", fontsize=8)
        linie_conv, = self.ax_conv.plot([], [], color="tab:blue")
        self.ax_conv.set_xlim(0, nr_iteratii)

        self.ruleaza = True
        for _ in range(nr_iteratii + 1):
            if not self.ruleaza or not plt.fignum_exists(self.fig.number):
                break

            # --- desenam starea curenta a roiului ---
            xs = [p.pozitie[0] for p in pso.roi]
            ys = [p.pozitie[1] for p in pso.roi]
            vx = [p.viteza[0] for p in pso.roi]
            vy = [p.viteza[1] for p in pso.roi]
            puncte.set_offsets(list(zip(xs, ys)))
            if sageti is not None:
                sageti.remove()
            sageti = ax.quiver(xs, ys, vx, vy, angles="xy", scale_units="xy", scale=1, color="blue", alpha=0.4, width=0.003)
            cel_mai_bun.set_offsets([pso.optim_social.pozitie])

            istoric = pso.istoric_fitness
            linie_conv.set_data(range(len(istoric)), istoric)
            self.ax_conv.set_ylim(min(istoric) - 2, max(istoric) + 2)
            ax.set_title(f"{self.radio.value_selected} | iteratia {pso.iteratie_curenta} | "
                         f"cel mai bun: {pso.optim_social.fitness:.1f} {unitate} la "
                         f"({pso.optim_social.pozitie[0]:.2f}, {pso.optim_social.pozitie[1]:.2f}) m")
            plt.pause(0.08)

            if pso.iteratie_curenta < nr_iteratii:
                pso.iteratie()   # <-- O iteratie a algoritmului PSO

        self.ruleaza = False
        if plt.fignum_exists(self.fig.number):
            self.deseneaza_semnal(pso.optim_social.pozitie)
            print(f"[{nume_fitness} | {varianta}] Rezultat: router la "
                  f"({pso.optim_social.pozitie[0]:.2f}, {pso.optim_social.pozitie[1]:.2f}) m, "
                  f"fitness {pso.optim_social.fitness:.2f} {unitate}")

    def deseneaza_semnal(self, pozitie):
        ax = self.ax_semnal
        ax.clear()
        harta = problema.harta_semnal(pozitie)
        img = ax.imshow(harta, origin="lower", cmap="RdYlGn", vmin=-95, vmax=-35,
                        extent=[0, problema.LATIME, 0, problema.INALTIME])
        ax.contour(harta, levels=[problema.PRAG_SEMNAL], colors="black",
                   linewidths=1, linestyles="--",
                   extent=[0, problema.LATIME, 0, problema.INALTIME])
        deseneaza_pereti(ax)
        ax.plot(pozitie[0], pozitie[1], "b*", markersize=15)
        ax.set_aspect("equal")
        ax.set_title(f"Semnal (dBm); linia punctata = prag {problema.PRAG_SEMNAL:.0f} dBm",
                     fontsize=9)
        if not hasattr(self, "colorbar"):
            self.colorbar = self.fig.colorbar(img, ax=ax, fraction=0.03)
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    Aplicatie()
