import sys

class CustomException(Exception):
    def __init__(self, error_message, error_detail: sys):
        _, _, exc_tb = error_detail.exc_info()

        self.file_name = exc_tb.tb_frame.f_code.co_filename
        self.line_number = exc_tb.tb_lineno
        self.error_message = str(error_message)

    def __str__(self):
        return f"Error in {self.file_name}, line {self.line_number}: {self.error_message}"