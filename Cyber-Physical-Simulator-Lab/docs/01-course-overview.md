# 1. Course overview

## What the course is for

A microgrid is a small power system that can run on its own: local generation, local demand, and a control system that keeps the two balanced. Modern microgrids are controlled over a network, and that network can be attacked. Security courses usually teach the network side (packets, protocols, authentication) and power engineering courses teach the physical side (frequency, inertia, load shedding). Students rarely get to see one cause the other.

This course connects the two. Most of its attacks and defenses are scored by what happens to the electricity: how far the frequency falls, how much energy goes unserved, whether the controller loses coordination. Some experiments measure something else. In 3.4 an eavesdropper is judged by the error rate it causes, and 4.6 and 4.7 return notification and traffic-analysis results, with no electrical outcome. Experiment 4.1 and Capstone C.4 judge a defense on both sides of the ledger, meaning the forged commands it lets through and the real commands it admits, so that no defense looks like a free 100 %.

The course also covers quantum key distribution (QKD). My thesis studies whether quantum-derived keys can protect microgrid control traffic, so Lab 3 lets students generate keys with six QKD protocols and see where the keys come from, how noise and eavesdroppers eat into them, and what that means for a control link that needs fresh keys.

## Who it is for

Upper-level undergraduates or first-year graduate students in cybersecurity, computer engineering or power engineering. No programming is needed. Students interact only with the window: controls (some with sliders), optional preset setups, a notes box, and a quiz at the end of each lab. Each lab has three to five experiments and was designed for roughly 60 to 90 minutes; this has not yet been timed with real students.

## The five labs

| Lab | Title | What students do |
|---|---|---|
| 1 | How a microgrid works | Watch solar and wind output change with weather and time of day, check whether a generation mix covers a day of demand, see how the grid frequency reacts when generation is lost at noon versus 2 a.m., and see what happens to control when the network gets busy |
| 2 | Classical communications and SCADA | Watch real industrial protocol frames (Modbus/TCP, DNP3, IEC 60870-5-104, IEC 61850 GOOSE) cross a small network, see a queue fill and frames drop in front of a slow link, and read every field of a frame with its bytes highlighted |
| 3 | Quantum key establishment | Compare key rates across protocols, run any of six QKD protocols pulse by pulse, add channel loss, detector noise and an intercept-resend eavesdropper, and see when the protocol aborts |
| 4 | Attacks and defenses | Send forged control commands with and without authentication, face an insider who holds valid keys, and flood the control network; the forged-command experiments compare healthy, attacked and defended runs |
| 5 | Energy and cyber working together | See which actions stay local and which are delivered messages: flood the setpoints, compare a battery limited by power with one limited by energy, tell a demand attack from a forged breaker command, and reprogram a safety system |

## How a student moves through the course

**The student signs in first.** When the window opens, a student types a name and a student ID. The ID decides which record folder on this computer holds their runs and progress; the name is only shown. Two students who share a computer therefore have separate records. This is identification, not authentication, and everything stays on the computer (document 03).

**Labs open in order.** Lab 1 is open at the start. Passing a lab's quiz (70 % or more) opens the next one: Lab 2 after Lab 1, Lab 3 after Lab 2, Lab 4 after Lab 3, and Lab 5 after Lab 4. Each window holds one lab, opened with that lab's launcher. Opening a locked lab shows only a page that says which quiz to pass first.

**Every ready experiment follows the same pattern.** Inside a lab the experiments open one after another.

1. **Question.** A one-line question at the top of the Parameters panel, for example "Is the same fault more dangerous at noon than at 2 a.m.?"
2. **Setups.** The **Setups** panel offers two presets, A and B (A to D in experiment 2.3), which usually differ in one thing (a clear day against an overcast day, a slow link against a fast one). Loading one fills in the controls. They are optional, and students can set the controls themselves.
3. **Run and submit.** The student presses **Run**, reads the result, and uses **Submit run to my record**. One submitted run per experiment is enough, and it opens the next experiment. Experiment 4.7 is recorded from the Capture tab instead (document 03).
4. **Free exploration.** Run (explore) needs nothing written first, and after the first run of an experiment in a session it reruns automatically when a control changes. A held result can be compared with a new one on the same figure.

**A quiz ends each lab.** It opens when every ready experiment of the lab has a submitted run. The pass mark is 70 %, students can retry as often as they like, and passing opens the next lab.

**Every finished run is recorded automatically.** Runs started with Run and automatic reruns are written to a run history in the student's own record folder as soon as they finish, whether or not the student submits them. The run history is never used for credit or lab order; only submitted runs and quiz results are (document 03).

Labs 1 to 5 have 21 ready experiments in total, and the Capstone adds four. The window does not grade written work. Notes stay on the student's computer and are not part of the record. The one written answer kept in the record is the reflection for experiment 4.7, which is not graded.

## Draft learning outcomes

These are a first draft.

**Lab 1.** Students will be able to (a) explain why solar output depends on weather and latitude and why wind output is so sensitive to wind speed; (b) identify when a generation mix fails to meet demand over a day and what storage would change; (c) explain why the same loss of generation is more dangerous when inverter-based generation supplies a large share of the load; (d) describe how a congested control network degrades coordination while local fallback keeps the lights on.

**Lab 2.** Students will be able to (a) trace request and response frames across a switched network and separate transmission time from propagation delay; (b) explain how a queue builds when arrivals outpace a link, why frames are dropped at that link and not elsewhere, and what TCP would do differently; (c) identify the Ethernet, IP, TCP and protocol layers of Modbus, DNP3 and IEC-104 frames, and explain how GOOSE avoids IP and TCP; (d) find the fields that tie a response to its request.

**Lab 3.** Students will be able to (a) relate quantum bit error rate (QBER) to the amount of secret key that survives; (b) compare QKD protocols by error tolerance and key yield, and distinguish cited limits from model outputs; (c) trace individual pulses through preparation, measurement, sifting and error estimation; (d) explain why an intercept-resend eavesdropper raises the error rate and why that protects the legitimate users.

**Lab 4.** Students will be able to (a) explain what message authentication can and cannot prevent; (b) explain why an insider with valid credentials defeats sender authentication and how multi-party approval limits the damage; (c) distinguish a flooding attack from a forgery attack and explain why authentication cannot restore a flooded link.

**Lab 5.** Students will be able to connect cyber events to energy outcomes, distinguish local control from delivered messages, compare battery power and energy limits, and explain the difference between cluster and utility authority.

**Capstone.** After you pass the quizzes of Labs 1 to 4, the Capstone brings them together in a microgrid incident review. Four experiments (C.1 to C.4) open one after another: a generation loss, a congested control link, key rate under noise, and a forged command. Each is a separate run; use the four findings together to reason about the incident, but no result feeds the next run. After the four experiments you take an eight-question Capstone quiz (6 of 8 to pass). Open it with run_capstone.sh (Mac) or run_capstone.bat (Windows). Experiment C.1 has an Energy tab that replays the run's frequency, with lights for load shedding, a generator trip and a collapse (final outcomes only). Lab 5 is optional and not needed for the Capstone.

## Design decisions, and why

**A sealed engine in Docker, with a native window.** The simulations run in a Docker container started by the window. This gives every student the identical engine on Mac, Windows and Linux, needs no internet once installed, and keeps students from editing the model code by accident. The window itself is a native desktop program (Python and Qt), not a web page or a terminal, because the course is meant to feel like a lab instrument. The two talk over a local connection protected by a one-time token. Tested on Apple Silicon Macs. Intel Macs, Windows 10/11 and Linux are expected to work but have not been tested yet.

**A plain, MATLAB-style layout.** Labs tree on the left, figure and table in the middle, parameters on the right, command window at the bottom. Students who have used MATLAB or similar tools recognise it immediately. There is a slot for a background figure in each lab so illustrations can be added later.

**Analytic, fast models in round one.** Every experiment runs in well under three seconds on a laptop (0.3 to 2 seconds in the test on 4 October 2026). The labs deliberately do not use the heavy parts of the research simulator (the AC power-flow solver, the SeQUeNCe quantum network simulator, a real ns-3 build). Students can therefore change one thing and rerun immediately, which matters more for teaching than model fidelity. The limits of each model are stated in every result.

**Labs in order, with a quiz.** Experiments open one at a time, each lab ends in a quiz, and the next lab opens when the quiz is passed. Preset setups give students a common starting point, progress stays on the student's computer, and exploration is free, so curious students are not slowed down.

**Times New Roman, 14 points by default, and adjustable.** The whole window uses one readable serif face, at 14 points unless the student changes it. Panels whose columns must line up (command window, provenance, hexadecimal bytes) use a fixed-width face instead. Since version 2.2.0 the text size can be changed from 10 to 24 points with buttons in the toolbar, the View menu or the keyboard (document 03). A size that the screen is too small to show without cutting something off is greyed out instead of offered. Above 100% display scaling, the Lab 3 Stepper may scroll vertically, but never sideways.

**Two appearance choices, and never color alone.** The toolbar and the View menu offer Light or Dark, and Standard or Distinct colors (document 03). Distinct colors keeps every color that carries meaning clearly different for people who see colors differently. Letters, line patterns and words repeat what the colors show, so no information depends on color.

**Lesson content as data.** Each lab is a versioned JSON file (`app/cps_window/content/lab*.json`) holding the questions, parameters, summary templates, setups and quiz. Corrected wording can be shipped as an updated file without reinstalling the window or the engine. A newer file placed in the student's data folder wins over the built-in one, as long as it leaves the experiment settings, setups and quiz questions unchanged (document 03).

**The research code is called, not copied or changed.** The teaching layer wraps existing research functions without modifying them. The research simulator itself comes in as a snapshot pinned to one commit, so ongoing research work never changes the course by accident. A result in Lab 4, for example, comes from the same scenario runner that produced the thesis results. Where the labs needed something the research code does not have (per-pulse QKD simulators, a teaching demand curve, weather presets), it was written as new teaching code and labelled as such.

**Honesty in every result.** Each result carries model notes ("Analytic asymptotic key-rate model. Not a finite-key or hardware result.") that appear in the Command Window and the Provenance panel. Places where the research code disagrees with the literature are taught rather than hidden, for example BB84's key running out at 9.8 % error in this model against the cited 11 %.

## Relationship to the research simulator

QuAM v2 is a co-simulation testbed: a power model, a packet-level communications model, a quantum key layer (SeQUeNCe), and a set of documented attacks (Industroyer, TRITON, Maroochy, protocol flooding) and defenses (classical bundles, post-quantum signatures, eight quantum-defense primitives). The education layer exposes a small, fixed set of experiments from it through an allowlist. Students cannot reach any other function of the simulator, cannot send code, and cannot change the models.
