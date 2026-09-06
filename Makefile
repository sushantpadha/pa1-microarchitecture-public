# Build the PA-1 reports.
#   make            -> combined report.pdf + task1/task1_report.pdf + task2/task2_report.pdf
#   make task1      -> task1/task1_report.pdf only
#   make task2      -> task2/task2_report.pdf only
#   make clean      -> remove build dir and generated PDFs
#
# Sources: report/*.tex and report/sections/*.tex. Figures: answers/plots/.
# The task PDFs are placed where the Moodle submission layout expects them.

LATEXMK := latexmk -pdf -interaction=nonstopmode -halt-on-error -cd -outdir=build

.PHONY: all task1 task2 combined clean
all: combined task1 task2
task1: task1/task1_report.pdf
task2: task2/task2_report.pdf
combined: report.pdf

task1/task1_report.pdf: report/task1_report.tex report/common.tex $(wildcard report/sections/1*.tex)
	$(LATEXMK) report/task1_report.tex
	@cp report/build/task1_report.pdf $@
	@echo "wrote $@"

task2/task2_report.pdf: report/task2_report.tex report/common.tex $(wildcard report/sections/2*.tex)
	$(LATEXMK) report/task2_report.tex
	@cp report/build/task2_report.pdf $@
	@echo "wrote $@"

report.pdf: report/report.tex report/common.tex $(wildcard report/sections/*.tex)
	$(LATEXMK) report/report.tex
	@cp report/build/report.pdf $@
	@echo "wrote $@"

clean:
	rm -rf report/build report.pdf task1/task1_report.pdf task2/task2_report.pdf
