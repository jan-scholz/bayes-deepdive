.PHONY: install run test clean clean-all

install:
	@echo "Nothing to install: index.html is self-contained"

run:
	open index.html

test:
	@echo "No tests"

clean:
	@true

clean-all: clean
