#!/usr/bin/env python3

import requests
from flask import Flask, request, jsonify

app = Flask(__name__)

COMPILER_EXPLORER_URL = 'https://godbolt.org/api'

@app.route('/analyze', methods=['POST'])
def analyze_code():
    data = request.json
    code = data.get('code')
    language = data.get('language')
    compiler = data.get('compiler')

    if not all([code, language, compiler]):
        return jsonify({'error': 'Missing required parameters'}), 400

    url = f'{COMPILER_EXPLORER_URL}/assembly?lang={language}&compiler={compiler}&asm-variant=att&source=' + requests.utils.quote(code)
    response = requests.get(url)

    if response.status_code != 200:
        return jsonify({'error': 'Failed to analyze code'}), response.status_code

    assembly_output = response.json()
    return jsonify(assembly_output)

if __name__ == '__main__':
    app.run(debug=True)