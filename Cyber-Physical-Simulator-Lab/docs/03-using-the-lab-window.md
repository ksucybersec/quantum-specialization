# 3. Using the lab window

## Layout

| Panel | Where | What it holds |
|---|---|---|
| **Labs** | top left | The lab you opened: its experiments and its quiz. Experiments that are not open yet are greyed, planned ones are marked `(planned)`, and the lab and its quiz are marked as passed once you pass the quiz. |
| **Setups** | below the Labs tree | Optional presets for the selected experiment: **Load setup A** and **B** (A to D in experiment 2.3). Loading one fills in the controls; you then press Run. |
| **Workspace** | centre | Seven tabs: **Figure**, **Table**, **Background**, **Stepper** (Lab 3.3 results), **Network** (Lab 2 results; for Lab 4 experiments 4.1, 4.2, 4.3, 4.6 and 4.7 and Capstone C.4 it is named **Simulation**), **Capture** (experiment 4.7) and **Energy** (Lab 1 experiments 1.1 to 1.4 and Capstone C.1). A tab that does not apply is greyed. A finished run shows the Figure, or the Network or Simulation view where there is one. The lab quiz takes the whole centre of the window. |
| **Parameters** | right | The experiment's question in bold, its controls (some with sliders), the random seed, **Run (explore)**, **Stop**, and the switch for automatic reruns. |
| **Toolbars** | top | A **Run** toolbar (Run, Stop, Submit run to my record) and a **View** toolbar (Appearance, Colors and the text size buttons, described below). They share one row while both fit the window and the View toolbar moves to a second row when they do not. |
| **Status bar** | bottom | Messages on the left; on the right, from left to right, "Signed in as NAME (ID)", a **Switch** button, and the engine state. |
| **Notes** | bottom | One notebook box for each experiment, for your own notes. They are saved on this computer and are not part of your record. |
| **Command Window**, **Provenance**, **Progress** | bottom, tabbed with Notes | A running log of calls and results; exactly what produced the result on screen; and your progress in this lab. |

All text is Times New Roman, at 14 points unless the student changes the size (see "Text size" below). The command window, the provenance panel and the hexadecimal bytes in the Network tab use a fixed-width font at 13/14 of that size, because their columns and byte offsets have to line up. Every panel except the workspace can be moved, floated or closed and brought back from the **View** menu.

The window opens at 1440x900, or at the screen's size if the screen is smaller. At 14 points it can be shrunk to 1061x624, so it fits a 1280x800 laptop screen; larger text needs a larger window (24 points needs 1206x762). On a small screen the Stepper and Network tabs scroll up and down instead of squeezing their contents (never sideways), and the divider in the Network tab can be dragged to give the network picture or the inspector more room. The Notes panel scrolls when it is too short for its box. Bar labels under a figure wrap onto two rows when space is short; only in the narrowest windows (under about 1090 pixels wide) can a long word be shortened with "…" (for example "Disclo…" in the 3.3 funnel), and pointing at the bar shows its full name.

## Signing in

When the program starts, a sign-in window opens before the lab. Cancelling it quits the program; there is no guest mode.

Type your name and your student ID and press **Sign in**.

- The **student ID decides the record**: it picks the folder that holds your runs and progress. The name is stored in that folder and shown in the window title and the status bar ("Signed in as Ada Lovelace (ada01)"). IDs use letters, digits, ".", "_" and "-" (1 to 32 characters) and are not case-sensitive; names can have up to 60 characters.
- The last name and ID that signed in on this computer are filled in next time. **Not me** clears them, so the next student does not start from someone else's name.
- If the ID already has a record under a different name, the window asks "Is this you?", showing the name it has stored. "Yes" opens that record under the stored name; "No, let me fix my ID" goes back to the form.
- A computer that holds a record from before sign-in existed (before version 2.2.0) offers it once to the first new student ID that signs in: "An earlier record ... Is it yours?". "Yes, it is mine" makes it that student's record, by adding one small file (`student.json`) next to it and noting who signed in last (`signin.json`, the sign-in hint that is prefilled next time); nothing is moved or rewritten, and other IDs get folders of their own. "No, start a new record" leaves it for someone else to claim.

**Switching.** **File, Switch student...**, or the **Switch** button at the right end of the status bar, opens the same sign-in window. The window will not switch while a run is going. If you have notes, quiz answers you have not submitted or a run you have not submitted, it asks first. Unsubmitted quiz answers and runs are not kept (the runs stay in the run history), and your notes come back when you sign in again. After a switch the next person sees their own record and notes, with no result, held result or waiting rerun from the person before.

**What this is, and is not.** Name and ID sign-in is identification, not authentication. Anyone at the computer can type another student's ID and open that record. What stays on the computer is described under "Where everything is kept" below.

## Labs and experiments open in order

Each window holds one lab. Open it with that lab's launcher: `run_lab1` to `run_lab5` or `run_capstone` (`.sh` on Mac and Linux, `.bat` on Windows), or on a Mac the apps in `launchers/mac`. `Open Lab (Mac).command` and `run_lab` open Lab 1.

Lab 1 is open from the start. Lab 2 opens when you pass the Lab 1 quiz, and Labs 3, 4 and 5 each open when you pass the quiz of the lab before. The Capstone opens when you have passed the quizzes of Labs 1 to 4. If you open a locked lab, the window shows a page headed "This lab is locked." that says what to pass first, with **Try again** and **Quit** buttons.

Inside a lab the experiments open in order. The next one opens when you have submitted a run of the one before it, and a greyed experiment says which one to submit first. The lab's quiz opens when every ready experiment has a submitted run. Planned experiments (such as 3.5) do not count.

## Working through an experiment

1. **Read** the question in the Parameters panel and the Background tab.
2. **Set the controls**, or load a preset from the **Setups** panel. A preset only fills in the controls and the seed.
3. Press **Run (explore)**, or Ctrl+R (Cmd+R on a Mac). Nothing has to be written first.
4. **Read the result** (Figure, Table, Command Window, and the Stepper or Network tab where they apply).
5. **Submit** the run: File, Submit run to my record (Ctrl+S, Cmd+S on a Mac) or the toolbar button. One submitted run per experiment is enough. If you submit the same experiment again, the first submission is the one that stays in your record.

Experiment 4.7 is recorded from the **Capture** tab, not from a single run: make runs A and B, answer which device sent each event, write your reflection, and press **Finish the pair**. Its Run button is labelled "Run (explore, not recorded)".

Experiment 2.3 has four setups and an open exercise, which is not graded.

## The lab quiz

Select the lab's quiz at the bottom of the Labs tree. Answer every question and press **Submit quiz**. The pass mark is 70 %, and you can retry as often as you like. The page says whether an attempt asks all the questions or draws some from a larger pool. Some questions have a button that loads a setup into its experiment; run it there, then select the quiz again. After you submit, each question is marked, wrong answers come with an explanation, and **Try again** starts a new attempt.

Passing opens the next lab. A button "Start Lab N" followed by that lab's title appears on the quiz page and in the Progress panel, and opens the lab in the same window. When Labs 1 to 4 are passed, the Progress panel also offers a "Start Capstone" button.

## Exploring

**Run (explore)** runs the experiment with whatever is in the controls. Every run is recorded in the run history automatically.

**Automatic reruns.** After your first run of an experiment in a session, changing a control reruns it automatically, 0.4 seconds after the last change, using the latest settings. Only one job ever runs at a time; if one is already running, the latest settings wait and run after it. These runs are marked as automatic in the command window and recorded in the run history (as "auto"). They are never submitted automatically. The checkbox under Run turns them off. Stop, selecting another experiment, or an engine error cancels a waiting rerun. If you were on the Network or Stepper tab when a rerun started, and stayed there, its result opens on that tab again; otherwise the result shows the Figure. While any run started from the Network or Stepper tab is going, the window shows the Figure, because those tabs are off until the new result arrives.

**Sliders.** Some controls have a slider beside the number box (for example the solar array size in 1.3, the hour and fault size in 1.4, the burst settings in 2.2, the eavesdropper and noise in 3.3, the flood strength in 4.3). The slider moves in fixed steps and its ends are exactly the control's limits; typing a number moves the slider to the nearest step. A slider is never narrower than 140 pixels: when its label is long, the slider and number box move onto their own line under the label.

## Comparing two runs

**Hold this result** (above the figure) keeps the current result. Run again with different settings and the held run is drawn faded beside the new one, with a sentence under the figure listing what changed: the settings, and the quantities in the experiment's summary (for example "Changed settings: latitude_deg 35 to 60. Differences: energy_kwh: 607.518 (held) to 370.821 (now)"). Curves are overlaid only when both runs have the same axes and the same curves; bar charts are grouped only when their bars match. Otherwise the window says why it is not comparing. **Clear held result** removes it; choosing another experiment drops it too. In Lab 2 a run still opens the Network tab while a result is held; the comparison is on the Figure tab.

**Hover readouts.** Pointing at a curve shows the nearest stored point (curve, x, y, unit, and which run it came from); pointing at a bar shows its value. Nothing is interpolated. The Table tab has the same numbers for keyboard users.

## Run history and your record

A finished run goes to your run history. A run you submit also goes to your record. The two are kept apart.

**1. The run history (automatic).** As soon as a run finishes and the window has checked that it is the run it sent, it is written to your run history, whether or not you submit it. The Command Window says "recorded in your run history". A run that is cancelled, fails, or is rejected by the window's checks is not recorded. If the history cannot be written (for example the disk is full), the Command Window says so, the result is still shown, and the run can still be submitted.

Each run is stored as one line in `history.jsonl` (when it finished, lab and experiment, its kind, the settings and seed, and a summary line) and its complete result in `history/<run id>.json.gz` (compact JSON, gzip). The kind is `explore` (a run you started) or `auto` (an automatic rerun). The Progress panel has a **Run history** block: how many runs of each kind, how many are submitted to your record, the eight newest runs, and how many damaged lines were skipped.

To keep the folder from growing without bound, the history keeps at most 400 result files, 2,000 lines and 100 MB of compressed results. Once it holds more than 450 result files or 2,050 lines, or more than 100 MB, it deletes the oldest result files until 400 are left (and the size is back under 100 MB) and drops the oldest lines beyond 2,000. A line whose result file was deleted keeps its summary and has no result file. Pruning never touches your submitted record.

**2. Your record (what you submit).** **File, Submit run to my record** (Ctrl+S, Cmd+S on a Mac) or the toolbar button stores a run in your record. Only the record is used to open experiments, quizzes and labs. It is in the `gated-v1` folder inside your own folder:

- `state.json` lists your submitted experiments, your quiz attempts and the labs you have completed;
- `results/` holds the full result of each submitted experiment (for 4.7, also your answers and reflection).

The record is protected with a key kept on the computer. If a record file has been altered, a saved result is missing, or the record belongs to another student or was made on another computer, the window says it cannot trust the record and gives no credit from it. Do not edit or delete files in the `gated-v1` folders. A `progress.json` left by an older version of the lab is kept as it is and does not count.

**The run history is never used for credit or lab order.** Editing a line in it cannot earn anything. The window cannot reopen a run from the history, so to submit an experiment after closing the window, run it again.

## Where everything is kept

Everything below stays on the student's computer in the data folder: `~/Library/Application Support/QuAM Lab/` on a Mac, `%APPDATA%\QuAM Lab\` on Windows, `~/.local/share/quam-lab/` on Linux, or the folder named by `QUAM_LAB_DATA`. **File, Open my records folder** opens the folder of the person signed in.

```
<data folder>/
  settings.json             appearance, colors and text size (this computer, not per student)
  signin.json               the last student who signed in (name and ID, prefilled next time)
  content/                  updated lesson packs, shared by everyone
  gated-v1/root-key.json    the key that protects the records on this computer
  students/<ID>-<hash>/     one folder per student ID
      student.json            the ID, the name, when it was created
      gated-v1/               your record: state.json and results/
      history.jsonl, history/<run id>.json.gz     your run history
      notes.json              your notes
  progress.json, runs/ ...  an older record from before sign-in, if there is one
```

The `<hash>` in a student's folder name is the first 12 hex digits of the SHA-256 of the ID, so the folder name is safe for every file system.

**Privacy.** Nothing is sent anywhere: the lab has no server, no account system and no telemetry. A student's name, ID, runs, quiz answers, notes and history exist only in these files. They are plain JSON and gzip, readable by anyone who can open that folder, which includes anyone using the computer. Name and ID sign-in does not protect a record from another person at the same computer. If the folder is on a shared or managed computer, deleting it removes the records of everyone who used the lab there.

## The Network tab (Lab 2)

When a Lab 2 run finishes, the window opens the Network tab by itself (an automatic rerun does so only if you were on it), paused at the start ("Start: nothing sent yet"), so you choose when to press **Play** or **Next**. It shows named devices and cables, frames moving along the links, queue bars and drop counts, step and play controls, an event list, and a frame inspector that highlights each field's bytes.

For Lab 4, the fifth tab is **Simulation** even before a run, when it says "Run the experiment to watch it step by step here." It opens by itself after a run. Network choices cover topology, traffic and attacker site; 4.6 and 4.7 use the Larger network with Hierarchical or Meshed backbone only. The picture is a layout of logical links, not a cable map.

## The Energy tab (Lab 1 and Capstone C.1)

Experiments 1.1 to 1.4 and Capstone experiment C.1 have an **Energy** tab that replays the numbers from your run. For 1.1 to 1.3 it shows power in kW across the day. For 1.4 and C.1 it shows frequency over 60 s, with load shedding, and lights for a generator trip and for a collapse of the island. **Play** and **Pause** run the replay, **Back** and **Next** move one sample at a time, the slider jumps to any moment, and the speed list slows it down or speeds it up. The diagram is drawn with pictures: solar panels, a wind turbine and a small reactor for the sources, and a transmission pylon with power lines and a meter for the grid tie. The number of lit panels, the turbine speed, the reactor fill, the line thickness and the meter dial all follow the kW of the sample you are on, and the grid box also shows the total supply with a bar scaled to the day's highest total. For 1.4 and C.1 a generator and a pylon sit beside the frequency gauge. The tab follows the text-size setting, and a large window or Focus view gives a larger diagram. With **Reduce motion** on, Play is switched off; use Next or the slider. The lights show final outcomes only: they stay unlit until the replay reaches the last sample.

### Focus view and Pop out

When a tab feels cramped, the simulation tabs (Stepper, Network or Simulation, Capture and Energy) have two buttons in the top-right corner of the tab bar.

- **Focus view** hides the side panels so the tab uses the whole window; the diagram grows to fill the room. The button then reads **Show panels**. Press **Esc**, press **Ctrl+Shift+V**, click **Show panels**, or switch to another tab to bring the panels back. (View > Focus view does the same.)
- **Pop out** (Network or Simulation, Capture and Energy) moves the tab into a window of its own that you can resize, maximize and move. The tab keeps a short note while the window is open. **Dock back**, or closing the window, puts it back in the tab. Everything stays as you left it: the replay position, speed, chosen series and whether it is playing. The window follows your Light or Dark mode, text size and Reduce motion setting.

## The Stepper (Lab 3.3)

After a Lab 3.3 run the **Stepper** tab replays the first 60 pulses of that same run, one at a time. It never reruns the simulation; it only reads the record of what happened, and the totals at the top cover the whole run. Its storybook uses photon art for all six QKD protocols and follows the Reduce motion setting. The coloured boxes show each pulse's fate (**K** key, **S** disclosed in the error check, **D** discarded, **I** inconclusive, **L** lost, **B** Bell test, **M** coherence check, **d** decoy). The lanes show Alice, the channel or Eve, and Bob, and a sentence repeats the result in words. On a small screen or above 100% display scaling the page may scroll vertically, never sideways. The arrow keys step and Space plays when the Stepper has focus; the Table tab's selected row follows it.

## The Progress panel

The Progress tab (also Help, Course progress) shows the lab you opened: your quiz result (not tried yet, not passed yet with your best score, or passed) and each ready experiment with the number of runs you have made. The buttons for the next lab and the Capstone appear here once you have earned them. Below is the **Run history** block described above. If your record fails its check, a note says why.

## Appearance, colors and text size

Three choices change how the window looks. Each applies at once, without a restart, and can be set in two places that always agree: the **View toolbar** (always visible; on a Mac the menus are at the top of the screen, which is easy to miss) and the **View** menu.

| Choice | View toolbar | View menu |
|---|---|---|
| Appearance: **Light** (default) or **Dark** | the Light and Dark buttons after "Appearance:" | View, Appearance |
| Colors: **Standard** (default) or **Distinct colors** | the Standard and Distinct colors buttons after "Colors:" | View, Colors |
| Text size: eight sizes, 10, 12, 14 (default), 16, 18, 20, 22 and 24 points | **A-**, the current size ("14 pt") and **A+** | View, Text size: Increase (Ctrl+= or Ctrl++), Decrease (Ctrl+-), Reset to 14 pt (Ctrl+0), or pick one of the eight sizes (Cmd instead of Ctrl on a Mac) |

The toolbar buttons never take the keyboard focus, so clicking one while typing a note leaves the cursor where it was.

**Colors.** **Distinct colors** is a second set of colors chosen so that the colors that have to be told apart stay clearly different for people who see colors differently, including red-green and blue-yellow differences. These are the curves, reference lines and held runs in a figure, the four protocols in Lab 2, and the nine pulse outcomes in the Stepper. Light or Dark and Standard or Distinct colors make four combinations. Switching recolors the window in place: the experiment, its result, the notes, a held run, the frame and field picked in the Network tab, the Stepper's position, a replay that is playing and a rerun that is waiting all stay exactly as they were. Nothing is rerun, and nothing is written to a student's record or run history. Color is never the only cue: frames and pulses carry letters, curves have different line patterns, and the event list and the Stepper's sentence say the same thing in words.

**Text size.** The size applies to every text in the window, the figures, the Network tab (including the hexadecimal bytes) and the Stepper, and the experiment on screen, its result, the notes, a held run and the Network and Stepper positions stay as they were. Text size changes write no student record and no run history; they change `settings.json` only.

- A size that the screen is too small to show without cutting something off or scrolling sideways is **greyed out** in the menu, with the tooltip "needs a larger screen", and A+ and Increase do not step onto it. In testing, a 1440x900 screen offers all eight sizes; a 1280x800 screen offers 10 to 18 points and greys out 20 to 24. A later version may improve the layout further.
- The toolbar wraps. At large sizes the Run toolbar and the View toolbar no longer fit on one line, and the View toolbar moves to a second row (from 20 points on a 1440-wide window, from 18 points on a 1280-wide one); it moves back when there is room.
- The panels never scroll sideways at an offered size. At the largest sizes the Notes panel and the Network tab may scroll up and down.
- Buttons and check boxes in the Setups and Parameters panels, and answer choices on the quiz page, wrap their text onto a second line when there is not room for one, and a slider puts its number under it when the two do not fit on a line.

**Remembering the choices.** All three choices are kept for the next start in `settings.json`, at the top of the data folder: they belong to the computer, not to a student, and they apply at the sign-in window too. The file is separate from every student's record and run history, so it cannot affect evidence or completion. The file is written as version 2: `{"version": 2, "appearance": ..., "colors": ..., "text_pt": ...}`. A version 1 file (from 2.1.x, no text size) loads as 14 points and is not rewritten until a choice changes. If the file is missing, unreadable, or has an unknown value, the window opens in Light, Standard colors and 14 points (a damaged file is mentioned in the command window). To reset all three choices, delete `settings.json`. If the folder cannot be written, the new look still applies and the status bar says it will not be remembered.

**Going back to an earlier window.** A window from version 2.1.x that reads a version 2 `settings.json` does not understand it and opens in its defaults (Light, Standard colors, and no text size). Nothing is damaged by that, and the 2.2.0 window reads the file again. An older window that saves a choice of its own would replace the file with its version 1 format, which has no text size, so the size would go back to 14 points (this last step was not tested).

## Menus and shortcuts

| Menu | Item | Shortcut |
|---|---|---|
| File | Submit run to my record | Ctrl+S (Cmd+S) |
| File | Open my records folder (the folder of the person signed in) | |
| File | Switch student... | |
| File | Quit | Cmd+Q on a Mac, Ctrl+Q on Linux |
| Run | Run (explore) | Ctrl+R (Cmd+R) |
| Run | Stop | Esc |
| View | Show or hide each panel; Appearance (Light, Dark); Colors (Standard, Distinct colors); Text size (Increase, Decrease, Reset to 14 pt, the eight sizes); Clear command window | Ctrl+= or Ctrl++, Ctrl+-, Ctrl+0 for the text size (Cmd on a Mac) |
| Help | Course progress; About and model limits; Content and engine versions | |

The Labs tree, the controls, the Notes box, the setup buttons and the quiz answers can all be reached with the Tab key.

## Updated lesson content

Lesson packs can be updated without reinstalling. A pack file placed in `<data folder>/content/` replaces the built-in one if its `content_version` is higher. A newer pack can correct wording such as titles, summaries and explanations. If it changes an experiment's settings or setups, or the quiz questions or answers, the window uses the pack shipped with the lab instead. A malformed pack, or one in an older format from before the lab quizzes, is skipped with a reason under Help, Content and engine versions. If an updated pack needs an engine or window feature that is not installed, its experiments are shown but blocked with a plain reason.

## When the engine does not start

The window opens on a startup page that reports progress. If the engine cannot start, it shows a plain-language reason (Docker not running, files changed, archive damaged) with **Try again** and **Quit**, and the rest of the window stays hidden. Document 02 lists the messages and fixes.
