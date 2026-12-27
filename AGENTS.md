# AGENTS.md

Guidance for coding agents working in this repository.

## Overview

Four independent C++/Qt 4 desktop projects from a 2011 computer vision course, kept for reference. Don't modernize or reformat the code unless asked.

## Layout

- `hwN/src/ProjectN.cpp`: the assignment work. This is the code worth reading.
- `hwN/src/mainwindow.*`, `main.cpp`: user interface from the course. `ProjectN.cpp` implements more methods of the same `MainWindow` class.
- `hwN/data/`: sample inputs. `hw4` has none.
- `README.md`: results and the parameters used for each project.

## Building

The Visual Studio 2010 projects and `.pro` files need Qt 4 on Windows. There is no CI and there are no tests, so changes can't be verified here. Say so when proposing one.

Changes to `master` go through a pull request.
