# Digital Play, Performance, and Wellbeing in Esports: A Telemetry-Based Aim-Trainer Demonstration

## Abstract

Digital games place rapid motor responses, visual attention, and decisions inside environments that can be engaging, demanding, and prolonged. This paper asks: **How do digital environments impact human motor skills, stress, decision-making, and long-term mental health?** It reviews relevant evidence and describes a reproducible Python demonstration: a short aim trainer that records click accuracy, reaction time, mouse-path deviation, keyboard response latency, and optional stress/fatigue self-ratings. Two scikit-learn Random Forest classifiers estimate hit probability and a fatigue-like performance state. Crucially, the models are trained only on explicitly simulated data; the resulting scores are not empirical findings about esports players. The prototype illustrates how within-session telemetry could support future research and a non-punitive interface adaptation, while also exposing limitations around construct validity, individual differences, confounding, and the lack of longitudinal mental-health measurement. No causal, clinical, or population-level conclusions can be drawn from the demonstration.

**Keywords:** esports, player telemetry, motor performance, cognitive fatigue, decision-making, stress, mental health, machine learning

## 1. Introduction

Esports competition combines fine-grained input control with time pressure, visual search, tactical choices, and social evaluation. A player’s performance in a digital environment is therefore not a single ability: it reflects learned motor routines and perceptual strategies, but also current attention, arousal, sleep, motivation, game design, and practice conditions. The same game can serve as deliberate skill practice and as a source of intense or extended engagement.

Research on action-video-game experience suggests that some perceptual and attentional skills can be associated with play, but findings are genre-specific and do not imply that every game improves every ability. Bediou et al. (2018) reported positive average effects across several cognitive domains in a meta-analysis, while noting publication-bias concerns and a need for more long-term intervention studies. A registered report by Campbell et al. (2024) found action-game players outperformed non-gamers on some measures, but the fatigue/control tasks did not differentially affect the groups; players did not appear more resilient to cognitive fatigue. Such results illustrate why cognitive and in-game performance should be measured directly rather than inferred from playtime.

Esports-specific evidence also cautions against simple conclusions. In a cross-sectional German survey of 1,038 players, most respondents rated their health as good or better, while 53.1% reported being overtired sometimes or more often; the authors found no relevant significant associations between media use, stress, and wellbeing in their regressions (Rudolf et al., 2022). A controlled sleep-deprivation experiment with 40 Rocket League players found worse sleepiness and psychomotor-vigilance outcomes after deprivation, but no overall worsening in Rocket League performance (Smithies et al., 2024). In a survey of 313 UK student esport competitors, stressors, sleep quality, burnout, and social phobia anxiety were associated with mental ill-health measures (Smith et al., 2022). These studies examine different outcomes and designs; cross-sectional associations do not establish that gaming caused mental-health effects, and acute sleep deprivation is not a measure of long-term gaming harm.

Mental health requires particular caution. Smith et al. (2022) examined predictors of mental ill health among esport competitors, a distinct question from detecting short-term changes in aim. The World Health Organization (WHO) defines gaming disorder in terms of impaired control, increasing priority over other activities, and continuation despite negative consequences, with significant functional impairment typically evident for at least 12 months. A few minutes of slower reactions cannot establish this diagnosis, predict it, or measure long-term wellbeing.

This project therefore uses a small telemetry tool to demonstrate measurement and data collection rather than claiming to diagnose fatigue or answer long-term health questions. Its research question is: **How do digital environments impact human motor skills, stress, decision-making, and long-term mental health?**

## 2. Background and conceptual framing

### 2.1 Motor skills and decision-making

Repeated target acquisition can exercise visual localization, movement planning, and rapid hand–eye coordination. But practice effects are task-dependent: improvement in a constrained aim trainer would not by itself establish transfer to a different game, sport, or everyday motor task. Decision-making in esports also depends on context: a target-click task measures a narrow response to a visible cue and does not reproduce tactical trade-offs, uncertainty, or team communication.

### 2.2 Stress and fatigue

Reaction time, path variability, misses, and keystroke latency are measurable performance signals. They are not specific biomarkers of stress or fatigue. Hardware latency, unfamiliarity, strategy, posture, visual conditions, interruptions, and individual baselines can change the same signals. Self-report may add context, but brief 1–5 ratings are not clinical scales. The prototype uses these measures as exploratory indicators and treats the model output as a prompt for reflection, not a fact about a player's mental state.

Keystroke timing has a broader history as a behavioral signal (Teh et al., 2013), but keystroke biometrics do not validate a single space-bar reaction as a fatigue measure. Similarly, a cross-sectional survey of esports and video-game players can describe self-reported stress and wellbeing but cannot determine whether gaming caused them to change. These distinctions motivate the prototype's conservative interpretation of both telemetry and self-ratings.

### 2.3 Long-term wellbeing

Long-term mental health is outside what a single session can measure. Establishing relationships with wellbeing would require repeated measurements over time, validated instruments, a suitable comparison design, adequate participant diversity, and careful handling of confounders. The WHO's diagnostic definition also underscores why an isolated game score should never be conflated with gaming disorder.

## 3. Demonstration design

### 3.1 Aim trainer and data collection

The Python/Tkinter application asks the participant to press Space before each target and then click the target. For every trial it records:

1. **Reaction time:** milliseconds from target appearance to click.
2. **Mouse jitter:** root-mean-square perpendicular deviation of the recorded pointer path from its straight start-to-click line, in screen pixels.
3. **Keyboard latency:** milliseconds from the Space cue to the keypress.
4. **Session minute:** elapsed minutes since the session began.
5. **Recent error rate:** miss proportion over up to the preceding ten trials.
6. **Outcome and model estimates:** whether the click hit, estimated probability of a hit, and estimated fatigue-proxy probability.

Participants can optionally rate stress and fatigue from 1 (low) to 5 (high) before and after a session. Files are written locally to CSV with a random session identifier; no name or account identifier is collected. Ratings can be skipped. This is a classroom prototype, not an approved human-subjects protocol.

The interface switches to a calmer color palette and displays a break reminder when the fatigue-proxy probability reaches 60%. Target size and task difficulty remain constant so the visual adaptation does not intentionally penalize a player. The threshold is a demonstration setting, not a medically or empirically validated cutoff.

### 3.2 Synthetic model and evaluation

`src/fatigue_model.py` generates 6,000 synthetic trials. A simulated latent fatigue variable increases probabilistically with session time and influences generated reaction time, mouse jitter, keyboard latency, and recent error rate. The synthetic hit label is sampled from a probability function over those inputs; the fatigue label is derived from the simulated latent variable. These labels are definitions in a toy simulation, not ground-truth labels from people.

Separate Random Forest classifiers predict (a) hit/miss and (b) the simulated fatigue label. A stratified random 75/25 training/holdout split is used; holdout accuracy, balanced accuracy, majority-class baseline, and ROC-AUC are written to `outputs/models/training_metrics.json`. Because the split samples the same synthetic mechanism as the training data, these metrics only test whether a model can recover patterns deliberately embedded in that generator. They cannot be described as real-world accuracy, validation on esports competitors, or evidence that the measured features identify fatigue.

The trainer uses these models to produce per-trial estimates and logs observed outcomes. It does not silently retrain on participants. Any future model trained from collected human data would need explicit consent, data-quality checks, participant-level separation between train and test sets, and a preregistered evaluation plan.

## 4. Results of the prototype

The artifact demonstrates three technical capabilities: (1) trial-level telemetry collection; (2) model-generated hit and fatigue-proxy probabilities; and (3) a responsive, non-punitive visual state change. With the included deterministic generator and 75/25 synthetic split, the saved models produced the following holdout metrics:

| Synthetic label | Accuracy | Majority-class baseline | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|---:|
| Hit/miss | 0.733 | 0.707 | 0.610 | 0.721 |
| Fatigue proxy | 0.874 | 0.715 | 0.875 | 0.951 |

These are simulation-recovery metrics, not research findings about players. In particular, the hit/miss model has low balanced accuracy, reflecting difficulty identifying the less common miss class; its apparent accuracy is only modestly above the majority-class baseline. The fatigue model recovers the simulation's constructed label more reliably, but this says nothing about whether the same inputs identify fatigue in humans.

No human participants were recruited, no real-world esports dataset was analyzed, and no stress, decision quality, or long-term mental-health outcome was tested. The project therefore has no empirical result about whether digital environments improve or harm any of those outcomes.

## 5. Discussion

The demo shows how telemetry could make a research question measurable at the level of a task: motor performance can be represented by response time, accuracy, and path characteristics; immediate subjective state can be sampled with short self-ratings; and an interface can respond to a possible decline without increasing difficulty. This is a useful starting point for investigating whether performance changes over a session and whether players find a gentle break prompt acceptable.

However, the system's main limitation is construct validity. A model trained on synthetic rules learns those rules; it cannot discover physiological fatigue, stress, or mental-health status in actual competitors. Performance decline can reflect many causes, and performance can remain stable while a player feels stressed. Conversely, a player may feel tired without showing slower responses in a brief task. The system should display uncertainty and avoid labels that imply diagnosis.

The interaction itself is also narrower than esports: each trial uses a visible target and a single click, without strategic decisions, opponents, teamwork, or the emotional context of competition. The application's keyboard cue is a standardized laboratory-like task, not a measure of natural in-game keystrokes. Participants' own devices and refresh rates may add latency that the prototype does not calibrate. A local demo also has no independent sample on which to assess generalization or fairness across different skill levels and accessibility needs.

Finally, the prototype is cross-sectional at most. Pre/post ratings within one session cannot establish a lasting impact on mental health. A more rigorous study would recruit a varied sample of players, collect repeated sessions and validated wellbeing measures, record relevant confounders (including sleep, practice history, game genre, and hardware), and compare trajectories against an appropriate control condition. Models should be evaluated on held-out participants—not randomly held-out trials from the same people—and calibrated before use. Ethics review, informed consent, data minimization, secure storage, and a clear deletion policy would be prerequisites.

## 6. Conclusion

Digital environments can tightly couple repeated motor actions and rapid decisions with feedback, time pressure, and prolonged engagement. Prior research supports investigating both potential cognitive benefits of particular game genres and possible wellbeing risks, but these effects are not universal and cannot be reduced to a short-term performance score. The accompanying Python artifact demonstrates how an aim trainer can collect telemetry and adapt its appearance, while deliberately marking its Random Forest outputs as synthetic-data estimates. It offers a method prototype—not evidence that the AI detects real fatigue, measures stress, predicts long-term mental health, or diagnoses gaming disorder.

## References

Bediou, B., Adams, D. M., Mayer, R. E., Tipton, E., Green, C. S., & Bavelier, D. (2018). Meta-analysis of action video game impact on perceptual, attentional, and cognitive skills. *Psychological Bulletin, 144*(1), 77–110. https://doi.org/10.1037/bul0000130

Campbell, M. J., Cregan, S. C., Joyce, J. M., Kowal, M., & Toth, A. J. (2024). Comparing the cognitive performance of action video game players and age-matched controls following a cognitively fatiguing task: A stage 2 registered report. *British Journal of Psychology, 115*(3), 363–385. https://doi.org/10.1111/bjop.12692

Rudolf, K., Soffner, M., Bickmann, P., Froböse, I., Tholl, C., Wechsler, K., & Grieben, C. (2022). Media consumption, stress and wellbeing of video game and eSports players in Germany: The eSports Study 2020. *Frontiers in Sports and Active Living, 4*, 665604. https://doi.org/10.3389/fspor.2022.665604

Smith, M. J., Sharpe, B. T., Arumuham, A., & Birch, P. D. J. (2022). Examining the predictors of mental ill health in esport competitors. *Healthcare, 10*(4), 626. https://doi.org/10.3390/healthcare10040626

Smithies, T. D., Toth, A. J., & Campbell, M. J. (2024). The effect of total sleep deprivation on the cognitive and in-game performance of Rocket League esport players. *Nature and Science of Sleep, 16*, 2183–2204. https://doi.org/10.2147/NSS.S470105

Teh, P. S., Teoh, A. B. J., & Yue, S. (2013). A survey of keystroke dynamics biometrics. *The Scientific World Journal, 2013*, 408280. https://doi.org/10.1155/2013/408280

World Health Organization. (n.d.). *Gaming disorder: Frequently asked questions*. https://www.who.int/standards/classifications/frequently-asked-questions/gaming-disorder
