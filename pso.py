"""
pso.py - Algoritmul de optimizare cu roi de particule (Particle Swarm Optimization).

Fisierul contine DOAR logica algoritmului. Nu stie nimic despre routere,
grafice sau interfata. Structura urmeaza cursul (IA05, slide-urile 31-37):
    Problema   - functia obiectiv si domeniul fiecarui parametru
    Parametri  - numarul de particule, W, C1, C2, viteza maxima, numarul de iteratii
    Particula  - pozitie, viteza, fitness, optim personal
    initializare(), limiteaza(), PSO.iteratie()

DIFERENTA FATA DE CURS: in curs algoritmul MINIMIZEAZA un cost. Problema noastra
urmareste MAXIMIZAREA acoperirii, deci comparatiile sunt inversate
(">" in loc de "<"), lucru echivalent, deoarece max f(x) = min -f(x).

Variante implementate (cum se alege optimul social pentru fiecare particula):
    "gbest"            - optimul intregului roi
    "lbest_social"     - optimul vecinilor de INDEX (inel: i-1, i, i+1)
    "lbest_geografic"  - optimul celor mai APROPIATE particule in spatiu

Formulele (slide-ul 25):
    v = W*v + C1*r1*(optim_personal - x) + C2*r2*(optim_social - x)
    x = x + v
"""

import math
import random


class Problema:
    """Problema de optimizare: functia obiectiv si domeniul fiecarui parametru."""

    def __init__(self, functie_obiectiv, domenii):
        self.functie_obiectiv = functie_obiectiv  # primeste o lista [x1, ..., xn], intoarce un numar
        self.domenii = domenii                    # lista de perechi (x_min, x_max)
        self.dimensiune = len(domenii)            # numarul de parametri ai functiei obiectiv

    def domeniu(self, i):
        """Domeniul parametrului i: (x_min, x_max)."""
        return self.domenii[i]


class Parametri:
    """Parametrii algoritmului (valorile implicite sunt cele recomandate in curs, slide-ul 30)."""

    def __init__(self, numar_particule=20, numar_iteratii=60,
                 w=0.73, c1=2.0, c2=2.0, alfa=0.1):
        self.numar_particule = numar_particule  # dimensiunea roiului
        self.numar_iteratii = numar_iteratii    # criteriul de terminare
        self.w = w                              # ponderea inertiei
        self.c1 = c1                            # constanta de acceleratie cognitiva
        self.c2 = c2                            # constanta de acceleratie sociala
        self.alfa = alfa                        # viteza maxima = alfa * (x_max - x_min)


class Particula:
    """O particula = o solutie candidat care se misca prin spatiul de cautare."""

    def __init__(self):
        self.pozitie = []           # lista de numere reale, ex: [x, y]
        self.viteza = []            # lista de numere reale, aceeasi dimensiune
        self.fitness = -math.inf    # valoarea functiei obiectiv in pozitia curenta
        self.optim_personal = None  # copie a particulei in cea mai buna pozitie vizitata


def copie(particula):
    """Copie a particulei (pozitie, viteza, fitness), folosita pentru optimul
    personal si optimul social. In pseudocod: "Optim-personal <- particula".
    Fara copie, optimul personal s-ar misca odata cu particula."""
    p = Particula()
    p.pozitie = list(particula.pozitie)
    p.fitness = particula.fitness
    return p


def limiteaza(valoare, minim, maxim):
    """Aduce valoarea in intervalul [minim, maxim]."""
    return min(max(valoare, minim), maxim)


def initializare(problema, parametri):
    """Creeaza roiul: pozitii aleatoare in domeniu, viteze 0 (ca in pseudocodul din curs)."""
    roi = []
    for _ in range(parametri.numar_particule):
        p = Particula()
        for d in range(problema.dimensiune):
            x_min, x_max = problema.domeniu(d)
            p.pozitie.append(random.uniform(x_min, x_max))
            p.viteza.append(0.0)
        p.fitness = problema.functie_obiectiv(p.pozitie)
        p.optim_personal = copie(p)
        roi.append(p)
    return roi


class PSO:
    def __init__(self, problema, parametri, varianta="gbest",
                 marime_vecinatate=3, seed=None):
        """
        problema          - obiect Problema
        parametri         - obiect Parametri
        varianta          - "gbest", "lbest_social" sau "lbest_geografic"
        marime_vecinatate - cate particule are o vecinatate lbest (curs: 3 sau 5)
        seed              - pentru rezultate reproductibile (optional)
        """
        if seed is not None:
            random.seed(seed)

        self.problema = problema
        self.parametri = parametri
        self.varianta = varianta
        self.marime_vecinatate = marime_vecinatate

        # Viteza maxima pe fiecare dimensiune: Vmax_d = alfa * (x_max - x_min)
        self.viteza_maxima = []
        for d in range(problema.dimensiune):
            x_min, x_max = problema.domeniu(d)
            self.viteza_maxima.append(parametri.alfa * (x_max - x_min))

        self.roi = initializare(problema, parametri)

        # optimul social al intregului roi (cea mai buna particula gasita vreodata)
        cea_mai_buna = max(self.roi, key=lambda p: p.fitness)
        self.optim_social = copie(cea_mai_buna)

        self.iteratie_curenta = 0
        self.istoric_fitness = [self.optim_social.fitness]  # pentru graficul de convergenta

    # ------------------------------------------------------------------
    # Vecinatati: ce optim social urmeaza particula i?
    # ------------------------------------------------------------------
    def vecini_sociali(self, i):
        """Vecinatate sociala (inel): particulele cu indici apropiati de i.
        Pentru marime 3: i-1, i, i+1. Nu depinde de pozitie."""
        n = len(self.roi)
        raza = self.marime_vecinatate // 2
        vecini = []
        for k in range(-raza, raza + 1):
            vecini.append((i + k) % n)
        return vecini

    def vecini_geografici(self, i):
        """Vecinatate geografica: cele mai apropiate particule de i in spatiul
        de cautare (inclusiv i). Se recalculeaza de fiecare data."""
        distante = []
        for j, p in enumerate(self.roi):
            distante.append((math.dist(self.roi[i].pozitie, p.pozitie), j))
        distante.sort()
        vecini = []
        for _, j in distante[:self.marime_vecinatate]:
            vecini.append(j)
        return vecini

    def optim_social_pentru(self, i):
        """Intoarce optimul social pe care il urmeaza particula i (y^ din curs)."""
        if self.varianta == "gbest":
            return self.optim_social

        if self.varianta == "lbest_social":
            vecini = self.vecini_sociali(i)
        elif self.varianta == "lbest_geografic":
            vecini = self.vecini_geografici(i)
        else:
            raise ValueError("Varianta necunoscuta: " + self.varianta)

        # cel mai bun optim personal din vecinatate
        cel_mai_bun = max(vecini, key=lambda j: self.roi[j].optim_personal.fitness)
        return self.roi[cel_mai_bun].optim_personal

    # ------------------------------------------------------------------
    # O iteratie: corpul buclei "pentru fiecare iteratie" din pseudocod
    # ------------------------------------------------------------------
    def iteratie(self):
        w, c1, c2 = self.parametri.w, self.parametri.c1, self.parametri.c2

        for i, particula in enumerate(self.roi):
            optim_social = self.optim_social_pentru(i)

            for d in range(self.problema.dimensiune):
                r1 = random.random()
                r2 = random.random()

                # actualizare viteza
                particula.viteza[d] = (w * particula.viteza[d]
                    + c1 * r1 * (particula.optim_personal.pozitie[d] - particula.pozitie[d])
                    + c2 * r2 * (optim_social.pozitie[d] - particula.pozitie[d]))
                particula.viteza[d] = limiteaza(particula.viteza[d],
                                                -self.viteza_maxima[d], self.viteza_maxima[d])

                # actualizare pozitie
                particula.pozitie[d] = particula.pozitie[d] + particula.viteza[d]
                x_min, x_max = self.problema.domeniu(d)
                particula.pozitie[d] = limiteaza(particula.pozitie[d], x_min, x_max)

            # evaluare
            particula.fitness = self.problema.functie_obiectiv(particula.pozitie)

            # actualizare optim personal si optim social (">" pentru ca maximizam)
            if particula.fitness > particula.optim_personal.fitness:
                particula.optim_personal = copie(particula)
                if particula.fitness > self.optim_social.fitness:
                    self.optim_social = copie(particula)

        self.iteratie_curenta += 1
        self.istoric_fitness.append(self.optim_social.fitness)

    def optimizare(self):
        """Ruleaza algoritmul complet, fara interfata. Intoarce optimul social."""
        for _ in range(self.parametri.numar_iteratii):
            self.iteratie()
        return self.optim_social
