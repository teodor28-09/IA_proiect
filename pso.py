# PSO pentru o problema cu 2 dimensiuni: pozitia (x, y)
# v = W*v + C1*r1*(optim_personal - x) + C2*r2*(optim_social - x)
# x = x + v

import math
import random


class Problema:
    def __init__(self, functie_obiectiv, x_min, x_max, y_min, y_max):
        self.functie_obiectiv = functie_obiectiv
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max


class Parametri:
    def __init__(self, numar_particule=20, numar_iteratii=60,
                 w=0.73, c1=2.0, c2=2.0, alfa=0.1):
        self.numar_particule = numar_particule
        self.numar_iteratii = numar_iteratii
        self.w = w                              # ponderea inertiei
        self.c1 = c1                            # constanta de acceleratie cognitiva
        self.c2 = c2                            # constanta de acceleratie sociala
        self.alfa = alfa                        # viteza maxima = alfa * (x_max - x_min)


class Particula:
    def __init__(self):
        self.x = 0.0             
        self.y = 0.0
        self.vx = 0.0              
        self.vy = 0.0
        self.fitness = -math.inf
        self.optim_personal = None


def copie(particula):
    p = Particula()
    p.x = particula.x
    p.y = particula.y
    p.fitness = particula.fitness
    return p


def limiteaza(valoare, minim, maxim):
    return min(max(valoare, minim), maxim)


def initializare(problema, parametri):
    roi = []
    for _ in range(parametri.numar_particule):
        p = Particula()
        p.x = random.uniform(problema.x_min, problema.x_max)
        p.y = random.uniform(problema.y_min, problema.y_max)
        p.fitness = problema.functie_obiectiv([p.x, p.y])
        p.optim_personal = copie(p)
        roi.append(p)
    return roi


class PSO:
    def __init__(self, problema, parametri, varianta="gbest",marime_vecinatate=3, seed=None):

        if seed is not None:
            random.seed(seed)

        self.problema = problema
        self.parametri = parametri
        self.varianta = varianta
        self.marime_vecinatate = marime_vecinatate

        self.vmax_x = parametri.alfa * (problema.x_max - problema.x_min)
        self.vmax_y = parametri.alfa * (problema.y_max - problema.y_min)

        self.roi = initializare(problema, parametri)

        cea_mai_buna = max(self.roi, key=lambda p: p.fitness)
        self.optim_social = copie(cea_mai_buna)

        self.iteratie_curenta = 0
        self.istoric_fitness = [self.optim_social.fitness]  # pentru graficul de convergenta

    def vecini_sociali(self, i):
        n = len(self.roi)
        raza = self.marime_vecinatate // 2
        vecini = []
        for k in range(-raza, raza + 1):
            vecini.append((i + k) % n)
        return vecini

    def vecini_geografici(self, i):
        pi = self.roi[i]
        distante = []
        for j, p in enumerate(self.roi):
            distanta = math.dist((pi.x, pi.y), (p.x, p.y))
            distante.append((distanta, j))
        distante.sort()
        vecini = []
        for _, j in distante[:self.marime_vecinatate]:
            vecini.append(j)
        return vecini

    def optim_social_pentru(self, i):
        if self.varianta == "gbest":
            return self.optim_social

        if self.varianta == "lbest_social":
            vecini = self.vecini_sociali(i)
        elif self.varianta == "lbest_geografic":
            vecini = self.vecini_geografici(i)
        else:
            raise ValueError("Varianta necunoscuta: " + self.varianta)

        cel_mai_bun = max(vecini, key=lambda j: self.roi[j].optim_personal.fitness)
        return self.roi[cel_mai_bun].optim_personal

    def iteratie(self):
        w, c1, c2 = self.parametri.w, self.parametri.c1, self.parametri.c2
        pb = self.problema

        for i, p in enumerate(self.roi):
            personal = p.optim_personal
            social = self.optim_social_pentru(i)

            # coordonata x
            r1 = random.random()
            r2 = random.random()
            p.vx = w * p.vx + c1 * r1 * (personal.x - p.x) + c2 * r2 * (social.x - p.x)
            p.vx = limiteaza(p.vx, -self.vmax_x, self.vmax_x)
            p.x = limiteaza(p.x + p.vx, pb.x_min, pb.x_max)

            # coordonata y
            r1 = random.random()
            r2 = random.random()
            p.vy = w * p.vy + c1 * r1 * (personal.y - p.y) + c2 * r2 * (social.y - p.y)
            p.vy = limiteaza(p.vy, -self.vmax_y, self.vmax_y)
            p.y = limiteaza(p.y + p.vy, pb.y_min, pb.y_max)

            p.fitness = pb.functie_obiectiv([p.x, p.y])

            if p.fitness > p.optim_personal.fitness:
                p.optim_personal = copie(p)
                if p.fitness > self.optim_social.fitness:
                    self.optim_social = copie(p)

        self.iteratie_curenta += 1
        self.istoric_fitness.append(self.optim_social.fitness)

    def optimizare(self):
        for _ in range(self.parametri.numar_iteratii):
            self.iteratie()
        return self.optim_social
