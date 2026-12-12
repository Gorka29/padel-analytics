# Sprint 23

Diario del sprint 23 (2026-12-11 → 2026-12-18). El cierre se añade al final, en su propia sección.

## 2026-12-11 — decisiones del usuario

- **Tolerancia de T-247 aceptada.** El usuario acepta la tolerancia que el PO propuso en `docs/progress/sprint-22.md`
  («Para el usuario»): en el criterio (b) de T-247, la media de `origen` de una celda puede subir frente a `main` como
  mucho 0,25 casos (2 de 160), siempre que la regla (b2) siga en «merece la pena» en 20–59 y en 60–99. La media de
  casos con error no sube en ninguna celda. No se pidió la regla estricta. El criterio de `docs/ROADMAP.md` dice ahora
  «propuesta por el PO y aceptada por el usuario (2026-12-11)» (PR #117). Las cifras no cambian.
- El TL y el revisor adversarial de T-247 diseñan y revisan contra esta tolerancia. Endurecerla o quitarla es una
  decisión del usuario, no del PO ni del TL.
