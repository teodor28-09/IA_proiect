# PSO – Amplasarea optimă a unui router Wi-Fi

Proiect IA – Tema 6: Optimizarea de tip roi de particule (Particle Swarm Optimization).

Căutăm poziția (x, y) a unui router într-un apartament de 20 × 12 m cu pereți
din beton, cărămidă și rigips. Algoritmul este testat pe **două funcții de fitness**:

1. **Acoperire (%)** – procentul din suprafață cu semnal ≥ −58 dBm (cât mai multă suprafață bună).
2. **Semnal minim (dBm)** – semnalul din cel mai slab punct al apartamentului (niciun colț fără semnal).

## Structura fișierelor

| Fișier | Ce conține |
|---|---|
| `pso.py` | **Doar algoritmul PSO** (gbest, lbest social, lbest geografic). Nu știe nimic despre routere sau grafice. |
| `problema_router.py` | **Doar problema**: planul apartamentului, modelul de propagare a semnalului, cele două funcții de fitness. |
| `interfata.py` | **Doar UI-ul**: animația 2D a particulelor, graficul de convergență, harta semnalului. |
| `comparatie.py` | Rulează fiecare variantă de 30 de ori pe ambele funcții de fitness și compară rezultatele (tabele + grafic). |

Legătura dintre ele este o singură linie:

```python
pso = PSO(functie_fitness=problema.fitness_acoperire,   # sau problema.fitness_semnal_minim
          limite_min=..., limite_max=..., varianta="gbest")
pso.pas()      # o iterație
```

## Instalare și rulare

```bash
pip install -r requirements.txt
python interfata.py      # animația
python comparatie.py     # comparația gbest / lbest
```

## Algoritmul pe scurt (pso.py)

Pentru fiecare particulă și fiecare dimensiune d:

```
v[d] = w*v[d] + c1*r1*(pbest[d] - x[d]) + c2*r2*(lider[d] - x[d])
x[d] = x[d] + v[d]
```

- `w = 0.729` (inerție), `c1 = c2 = 1.49445`, viteza limitată la 20% din domeniu
- **lider** = depinde de variantă:
  - `gbest` – cea mai bună poziție din tot roiul
  - `lbest_social` – cel mai bun pbest dintre vecinii de index (inel: i−1, i, i+1)
  - `lbest_geografic` – cel mai bun pbest dintre cele mai apropiate 3 particule în spațiu

## Modelul de semnal (problema_router.py)

```
semnal = P_TX − (PL0 + 10·n·log10(d)) − Σ atenuarea pereților traversați
```

P_TX = 20 dBm, PL0 = 40 dB, n = 3, beton 12 dB, cărămidă 7 dB, rigips 3 dB.
Semnalul se calculează în punctele unei grile de 0.25 m (~3800 de puncte).

- `fitness_acoperire` = procentul de puncte cu semnal ≥ −58 dBm
- `fitness_semnal_minim` = min(semnal) peste toate punctele
