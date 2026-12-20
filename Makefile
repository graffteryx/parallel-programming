# Короткие команды для Linux / WSL / суперкомпьютера.
# На Windows без make те же действия выполняются python-скриптами напрямую (см. README.md).
#
#   make build          собрать все программы
#   make data           сгенерировать исходные матрицы
#   make lab_01         полный цикл ЛР1: замеры, проверка, отчёт
#   make lab_02         полный цикл ЛР2 (потоки задаются THREADS="1 2 4 8")
#   make cluster        архив для суперкомпьютера (ЛР3)
#   make lab_03         проверка и отчёт ЛР3 по результатам с суперкомпьютера
#   make colab          архив для Google Colab (ЛР4)
#   make lab_04         отчёт ЛР4 по результатам из Colab
#   make lab_05         полный цикл ЛР5 (Stanford CS149, Program 1)
#   make run LAB=lab_01 ARGS="--order ijk"   один прогон серии с параметрами
#
# Параметры можно переопределить в файле .env (образец — .env.example).

-include .env

LAB    ?= lab_01
SIZES  ?= 200 400 800 1200 1600 2000
REPEAT ?= 5
ARGS   ?=
PY     ?= python3
THREADS ?= 1 2 4 8

.PHONY: build data run verify report clean lab_01 lab_02 cluster lab_03 colab lab_04 lab_05

build:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j

data:
	$(PY) scripts/generate.py --sizes $(SIZES)

run:
	$(PY) scripts/run.py $(LAB) --sizes $(SIZES) --repeat $(REPEAT) -- $(ARGS)

verify:
	$(PY) scripts/verify.py $(LAB)

report:
	$(PY) scripts/report.py $(LAB)

clean:
	rm -rf build

lab_01: build data
	$(PY) scripts/run.py lab_01 --sizes $(SIZES) --repeat $(REPEAT) -- --order ikj
	$(PY) scripts/run.py lab_01 --sizes $(SIZES) --repeat $(REPEAT) -- --order ijk
	$(PY) scripts/verify.py lab_01
	$(PY) scripts/report.py lab_01

lab_02: build data
	$(PY) scripts/run.py lab_02 --sizes $(SIZES) --threads $(THREADS) --repeat $(REPEAT)
	$(PY) scripts/verify.py lab_02
	$(PY) scripts/report.py lab_02

cluster:
	$(PY) scripts/pack_cluster.py

lab_03:
	$(PY) scripts/verify.py lab_03
	$(PY) scripts/report.py lab_03

colab:
	$(PY) scripts/pack_colab.py

lab_04:
	$(PY) scripts/report.py lab_04

lab_05: build
	$(PY) scripts/run_lab05.py
	$(PY) scripts/report.py lab_05
