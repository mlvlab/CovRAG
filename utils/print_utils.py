from colorama import Fore


def cyan(x: str) -> str:
    return f"{Fore.CYAN}{x}{Fore.RESET}"


def once_per_key():
    keys = set()

    def decorator(fn):
        def wrapper(*args, **kwargs):
            key = kwargs.get("key", args[0])
            if key not in keys:
                keys.add(key)
                fn(*args, **kwargs)

        return wrapper

    return decorator


@once_per_key()
def print_once(*args, **kwargs):
    print(*args, **kwargs)
