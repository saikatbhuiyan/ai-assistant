
from datetime import datetime
from pathlib import Path

# The only folder the file commands may read from. Next to this project, so it's
# found whichever folder the program is started from
DATA_FOLDER = Path(__file__).parent.parent / "data"

def get_current_time():
    """Return the current date and time."""
    
    return datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")


def roll_dice():
    """Simulate rolling a six-sided die and return the result."""
    
    import random
    return random.randint(1, 6)

def generate_password(length=12):
    """Generate a random password of specified length."""
    
    import string
    import secrets

    characters = string.ascii_letters + string.digits + string.punctuation
    password = ''.join(secrets.choice(characters) for _ in range(length))
    
    return password

def safe_file_path(file_name, folder=DATA_FOLDER):
    """
    Returns the full path of a file inside the folder.

    resolve() turns the name into the real location, following ".." and links,
    before it's checked. Checking the name as typed would let "../.env", an
    absolute path, or a link inside the folder reach any file on the computer.

    Raises:
        PermissionError: If the file is outside the folder, or is the folder.
    """
    folder = Path(folder).resolve()
    path = (folder / file_name).resolve()

    if folder not in path.parents:
        raise PermissionError(f"Access denied: {file_name}")

    return path


def read_text_file(file_path):
    """Read the content of a text file and return it as a string."""
    
    try:
        with open(file_path, 'r') as file:
            return file.read()
    except FileNotFoundError:
        return f"Error: The file '{file_path}' was not found."
    except Exception as e:
        return f"Error reading file '{file_path}': {e}"