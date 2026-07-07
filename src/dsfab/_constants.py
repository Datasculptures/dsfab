"""Exit-code constants. dsfab never calls sys.exit — these are for callers."""

EXIT_OK: int = 0
EXIT_WATERTIGHT_FAILURE: int = 11  # mesh not watertight / not printable
EXIT_CONSTRAINT_FAILURE: int = 12  # fit/size bound violated
