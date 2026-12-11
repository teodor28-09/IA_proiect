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

Legătura dintre ele (numele urmează structurile de date din curs: Problemă, Parametri, Particulă):

```python
pso = PSO(Problema(problema.fitness_acoperire, problema.DOMENII),
          Parametri(numar_particule=20, numar_iteratii=60),
          varianta="gbest")
pso.iteratie()      # o iterație (folosită de animație)
pso.optimizare()    # toate iterațiile; întoarce optimul social
```

## Instalare și rulare

```bash
pip install -r requirements.txt
python interfata.py      # animația
python comparatie.py     # comparația gbest / lbest
```

## Algoritmul pe scurt (pso.py)

Urmează pseudocodul din curs (IA05, slide-urile 31–37), cu o singură diferență:
cursul **minimizează** un cost, iar noi **maximizăm** acoperirea, deci comparațiile
sunt inversate (`>` în loc de `<`), echivalent cu max f = min −f.

Pentru fiecare particulă, pe rând:

```
v[d] = W*v[d] + C1*r1*(optim_personal[d] - x[d]) + C2*r2*(optim_social[d] - x[d])
v[d] = limiteaza(v[d], -Vmax[d], Vmax[d])
x[d] = limiteaza(x[d] + v[d], x_min[d], x_max[d])
fitness = functie_obiectiv(x)
dacă fitness > optim_personal.fitness: actualizează optimul personal (și, dacă e cazul, optimul social)
```

- Parametri (recomandările din curs): `W = 0.73`, `C1 = C2 = 2`, `Vmax[d] = 0.1·(x_max − x_min)`, 20 de particule, viteze inițiale 0
- **optim social** = depinde de variantă:
  - `gbest` – optimul întregului roi
  - `lbest_social` – cel mai bun optim personal dintre vecinii de index (inel: i−1, i, i+1)
  - `lbest_geografic` – cel mai bun optim personal dintre cele mai apropiate 3 particule în spațiu

## Modelul de semnal (problema_router.py)

```
semnal = P_TX − (PL0 + 10·n·log10(d)) − Σ atenuarea pereților traversați
```

P_TX = 20 dBm, PL0 = 40 dB, n = 3, beton 12 dB, cărămidă 7 dB, rigips 3 dB.
Semnalul se calculează în punctele unei grile de 0.25 m (~3800 de puncte).

- `fitness_acoperire` = procentul de puncte cu semnal ≥ −58 dBm
- `fitness_semnal_minim` = min(semnal) peste toate punctele
