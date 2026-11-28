import string
import requests


def is_valid_url(url):
    try:
        response = requests.head(url)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def guess_last_symbols_of_url(url_prefix, last_symbols_length=4):
    characters = string.ascii_letters + string.digits
    total_combinations = len(characters) ** last_symbols_length

    for i in range(total_combinations):
        guess = "".join(characters[(i // (len(characters) ** j)) % len(characters)] for j in range(last_symbols_length))
        full_url = url_prefix + guess
        valid = is_valid_url(full_url)
        print(f"{'Valid' if valid else 'Invalid'} URL: {full_url}")

        if valid:
            break  # Stop the loop if a valid URL is found

# Replace "example.com/" with the URL prefix you want to guess.
url_prefix_to_guess = "mega.nz/folder/ajowXLCa#V2J_t0XWulfVnoWdPP"
guess_last_symbols_of_url(url_prefix_to_guess)


