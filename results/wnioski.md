### Wnioski

| Hipoteza | Ocena | Uzasadnienie (próg 90%, MLP-3) |
|---|---|---|
| **H1**: sieć poprawia S/B | Potwierdzona | S/B rośnie z 0,065 do 0,70, istotność z 1,75 σ do 5,3 σ. |
| **H2**: wiele cech jest lepsze niż proste cięcie | Wskazanie, bez rozstrzygnięcia | Sieć: 5,3 σ, najlepsze proste cięcie: 3,4 σ. Różnica 1,9 σ ma 95% przedział od −0,2 do 4,0 σ, więc obejmuje zero. |
| **H3**: próg wpływa na istotność | Potwierdzona | Od 1,4 σ do 7,6 σ zależnie od progu. Wartości 7,6 σ nie wolno podawać jako wyniku, bo próg wybrano by po obejrzeniu danych. |
| **H0**: brak poprawy | Odrzucona względem braku selekcji | Zysk 3,6 σ, 95% przedział od 1,3 do 5,9 σ. Względem prostych cięć H0 nie da się pewnie odrzucić. |

**Architektura (E3):** różnice między sieciami są porównywalne z rozrzutem między inicjalizacjami (0,3–0,4 σ), więc żadna nie jest wyraźnie najlepsza.

**Ograniczenia**

- Liczba zdarzeń Υ przed selekcją jest słabo znana (103 ± 59), dlatego efektywności sygnału nie da się dobrze zmierzyć w próbce nieizolowanej.
- W próbce izolowanej sieć poprawia S/B, ale przy progu 90% zachowuje tylko 17% sygnału, a istotność spada. Nauczyła się cech Υ nieizolowanych i słabo przenosi się na inną kinematykę.
- Zależnie od stopnia wielomianu tła istotność po selekcji wynosi od 5,2 do 6,0 σ.
- Cechy i region masy przejęto z publikacji opartej na tych samych danych, więc jest to niezależna implementacja metody, a nie niezależne odkrycie.
