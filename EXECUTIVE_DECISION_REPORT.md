# 🏛️ Reporte Ejecutivo de Toma de Decisiones: Inferencia Causal, Contrafactuales y Asignación Óptima de Recursos

**Proyecto:** `causal-inference-counterfactuals-odysseus` — Laboratorio LaLonde (1986, $N = 614$)  
**Lead Architect:** [Guillén Concepción](https://www.linkedin.com/in/guillen-concepcion-25266b127) (*Senior Data Scientist & MLOps Engineer*)  
**Audiencia:** Dirección General, Comité de Inversiones, Operaciones y Ciencia de Datos  

---

## 1. Resumen Ejecutivo (Marco CoNVO)

* **Contexto (Context):** En la evaluación del programa de capacitación laboral *National Supported Work* (LaLonde, 1986; $N = 614$: `185` participantes y `429` controles), la comparación directa entre grupos arroja una diferencia bruta negativa de **`-$635.03` USD** en ingresos futuros (`re78`).
* **Necesidad (Need):** Evitar una decisión directiva errónea (cancelar un programa valioso por confundir correlación con causalidad) y determinar **a quién** debe asignarse el presupuesto para maximizar el retorno económico neto.
* **Visión (Vision):** Aplicar **Causalidad Parcial (OLS-HC3)**, **Estimación Contrafactual Doubly Robust (AIPW-ATT/CATE)**, **Balance de Covariables (SMD)**, **Test Placebo** y **Navaja de Occam (BIC)**.
* **Resultado (Outcome):**
  1. El impacto causal promedio sobre los participantes reales es positivo (**`AIPW ATT = +$1,315.05` USD**; **`OLS-HC3 = +$1,548.24` USD**, $p = 0.0394$).
  2. El programa **no funciona igual para todos**: la ganancia se concentra en **personas desempleadas en 1975**, especialmente con título secundario (**`CATE = +$2,748.15` USD**, IC 95%: `[$1,930.61, $3,633.58]`), mientras que en perfiles ya empleados en 1975 sin título genera un costo de oportunidad negativo (**`-$1,080.46` USD**).
  3. **Política Prescriptiva:** Pasar de una asignación universal (`100%` de la cohorte, valor neto `$35,995.95`) a una **asignación focalizada (`CATE > 0`, `52.4%` de la cohorte)** eleva el valor agregado total a **`$1,012,249.60` USD**, logrando una ganancia neta por focalización de **`+$976,253.65` USD**.

---

## 2. Argumentación Formal para Dirección (Modelo Toulmin)

| Elemento Toulmin | Formulación Ejecutiva Verificada |
| :--- | :--- |
| **Tesis (*Claim*)** | Se recomienda **mantener y focalizar** el programa de capacitación hacia candidatos con historial de desempleo previo (`re75 = 0`) y capital educativo base, en lugar de cancelarlo o aplicarlo de forma indiscriminada. |
| **Evidencia (*Data*)** | • Diferencia ingenua sesgada: `-$635.03` USD ($\text{corr}(T, \text{re75}) = -0.1302$).<br>• Efecto causal ajustado: `IPW ATE = +$414.47` USD; `AIPW ATT = +$1,315.05` USD; `OLS-HC3 treat = +$1,548.24` ($p = 0.0394$).<br>• Matriz 2×2 de Condiciones Combinadas (`CATE`): Desempleado + Título (`+$2,748.15`), Desempleado sin Título (`+$576.11`), Ocupado + Título (`-$303.62`), Ocupado sin Título (`-$1,080.46`). |
| **Garantía (*Warrant*)** | El balance de covariables tras ponderación IPW reduce drásticamente el sesgo de selección (ej. `is_black` pasa de $|\text{SMD}| = 1.6677$ a `0.1688`; `nodegree` de `0.2350` a `0.0580`), y el **Test Placebo** (30 permutaciones) arroja media `-$64.12` USD (`passed = true`), confirmando que el modelo no inventa efectos espurios. |
| **Respaldo (*Backing*)** | Econometría estándar de Rubin Potential Outcomes, estimadores Doubly Robust *cross-fitted* (5-fold), errores robustos White HC3 y selección parsimoniosa por Navaja de Occam (`Modelo Completo 10 params`, $\text{BIC} = 12,659.70$ vs. `Sobreparametrizado 15 params`, $\text{BIC} = 12,680.85$). |
| **Refutaciones (*Rebuttals*)** | 1. El IC 95% de `AIPW ATT` incluye parcialmente el cero (`[-$187.56, +$2,772.89]`) por el tamaño efectivo de muestra tras ponderación (`ESS tratados = 75.2` de `185`).<br>2. Si existieran confusores no observados simultáneos no capturados en `re74`/`re75`, los estimadores observacionales perderían precisión. |

---

## 3. Matriz de Escenarios de Decisión Prescriptiva

| Escenario | Regla Operativa | Cobertura | Retorno Promedio / Participante | Valor Agregado Total (`re78`) | Decisión Recomendada |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Cancelación (Error Ingenuo)** | Basarse en `-$635.03` USD y suspender el programa | `0%` | `$0.00` | `$0.00` | ❌ **Rechazar** (sesgo de selección) |
| **2. Asignación Universal** | Capacitar a toda la cohorte sin criterios de entrada | `100%` (`614`) | `+$58.63` USD | `$35,995.95` USD | ⚠️ **Ineficiente** (diluye retorno) |
| **3. Asignación Focalizada (`CATE > 0`)** | Priorizar perfiles con $\hat{\tau}(X) > 0$ (desempleados 75 / con título) | `52.4%` | **`+$3,143.63` USD** | **`$1,012,249.60` USD** | ✅ **Adoptar** (`+$976,253.65` vs. universal) |

---

## 4. Guardrails de Gobernanza y Monitoreo Operativo

1. **Regla de Soporte Común (Positividad):** Un `24.27%` de las observaciones requirió recorte (*clipping*) de *Propensity Score* en `[0.05, 0.95]`. No extrapolar recomendaciones automáticas a perfiles extremos fuera del soporte común sin revisión humana (*Human-in-the-Loop*).
2. **No usar Modelos Sobreparametrizados en Producción:** Bajo la **Navaja de Occam (BIC)**, añadir términos cuadráticos/cruzados (15 parámetros) empeora el BIC (`12,680.85` frente a `12,659.70` del modelo de 10 parámetros). Mantener el modelo completo parsimonioso.
3. **Causalidad Parcial en KPIs:** La capacitación explica $\Delta R^2 = 0.56\%$ por sí sola dentro de un $R^2$ total de `14.78%`; el historial previo (`re74` con $\Delta R^2 = 3.65\%$) y la educación (`educ` con $\Delta R^2 = 0.92\%$) siguen siendo determinantes estructurales del ingreso.

---

## 5. Glosario Técnico-Ejecutivo y Fórmulas Auditables

* **Causalidad Parcial (OLS-HC3):** $\widehat{\text{Var}}_{\text{HC3}}(\hat{\beta}) = (X^\top X)^{-1} \left(\sum_{i=1}^n \frac{\hat{\varepsilon}_i^2}{(1-h_{ii})^2} x_i x_i^\top\right) (X^\top X)^{-1}$
* **Standardized Mean Difference (SMD):** $\text{SMD} = \frac{\bar{X}_1 - \bar{X}_0}{\sqrt{(s_1^2 + s_0^2)/2}}$ (criterio de balance: $|\text{SMD}| < 0.10$).
* **Doubly Robust ATT (AIPW-ATT):** $\hat{\tau}_{\text{ATT}} = \frac{1}{n}\sum_{i=1}^n \left[\frac{T_i}{\hat{p}}(Y_i - \hat{\mu}_0(X_i)) - \frac{1-T_i}{\hat{p}}\frac{\hat{e}(X_i)}{1-\hat{e}(X_i)}(Y_i - \hat{\mu}_0(X_i))\right]$
* **Navaja de Occam (BIC):** $\text{BIC} = n \ln(\text{RSS}/n) + k \ln(n)$ (penaliza supuestos/parámetros redundantes $k$).

![Panel Maestro de Inferencia Causal](reports/figures/causal_analysis_master.png)
