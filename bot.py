import os
import logging
from collections import defaultdict

from dotenv import load_dotenv
from openai import AsyncOpenAI, APIError, RateLimitError, APITimeoutError
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from telegram.constants import ChatAction, ParseMode

load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful assistant. Answer concisely and clearly.",
)
MAX_HISTORY = 20
STREAM_UPDATE_INTERVAL = 15

if not TELEGRAM_BOT_TOKEN or not OPENAI_API_KEY:
    raise RuntimeError("Missing required environment variables")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


class ConversationManager:
    def __init__(self, max_history: int):
        self.max_history = max_history
        self.user_histories: dict[int, list[dict]] = defaultdict(list)
    
    def add_exchange(self, user_id: int, user_msg: str, assistant_msg: str):
        history = self.user_histories[user_id]
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg})
        if len(history) > self.max_history:
            self.user_histories[user_id] = history[-self.max_history:]
    
    def clear_history(self, user_id: int):
        self.user_histories[user_id].clear()
    
    def build_messages(self, user_id: int, user_text: str) -> list[dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self.user_histories[user_id])
        messages.append({"role": "user", "content": user_text})
        return messages


class OpenAIClient:
    def __init__(self, api_key: str, base_url: str | None, model: str):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
    
    async def stream_response(self, messages: list[dict]):
        return await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
        )


class TelegramBot:
    def __init__(self, token: str, model: str):
        self.token = token
        self.model = model
        self.conversation = ConversationManager(MAX_HISTORY)
        self.openai = OpenAIClient(OPENAI_API_KEY, API_BASE_URL, OPENAI_MODEL)
        self.app = None
    
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user = update.effective_user
        await update.message.reply_text(
            f" Привет, {user.first_name}!\n\n"
            f"Я — бот-прокси к OpenAI ({OPENAI_MODEL}).\n"
            f"Просто отправь мне текстовое сообщение, и я перешлю его нейросети.\n\n"
            f"Команды:\n"
            f"/clear — очистить историю диалога\n"
            f"/help — справка",
        )
    
    async def clear_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        self.conversation.clear_history(user_id)
        await update.message.reply_text("История диалога очищена.")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            " <b>Как пользоваться</b>\n\n"
            "Просто отправьте текстовое сообщение — бот перешлёт его модели "
            f"<code>{OPENAI_MODEL}</code> и вернёт ответ.\n\n"
            "Бот запоминает контекст последних сообщений, чтобы вести диалог.\n\n"
            "<b>Команды:</b>\n"
            "/start — приветствие\n"
            "/clear — очистить историю\n"
            "/help — эта справка",
            parse_mode=ParseMode.HTML,
        )
    
    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        user_text = update.message.text
        
        if not user_text:
            return
        
        logger.info("User %s sent: %s", user_id, user_text[:80])
        await update.message.chat.send_action(ChatAction.TYPING)
        
        messages = self.conversation.build_messages(user_id, user_text)
        
        try:
            stream = await self.openai.stream_response(messages)
            full_response = ""
            chunk_count = 0
            bot_message = None
            
            async for chunk in stream:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    full_response += delta.content
                    chunk_count += 1
                    
                    if bot_message is None:
                        bot_message = await update.message.reply_text(full_response)
                    elif chunk_count % STREAM_UPDATE_INTERVAL == 0:
                        try:
                            await bot_message.edit_text(full_response)
                        except Exception:
                            pass
            
            if bot_message and full_response:
                try:
                    await bot_message.edit_text(full_response)
                except Exception:
                    pass
            elif full_response:
                bot_message = await update.message.reply_text(full_response)
            else:
                await update.message.reply_text("Модель вернула пустой ответ.")
                return
            
            self.conversation.add_exchange(user_id, user_text, full_response)
            
        except RateLimitError:
            logger.warning("Rate limit hit for user %s", user_id)
            await update.message.reply_text(
                "Превышен лимит запросов к OpenAI. Подождите немного и попробуйте снова."
            )
        except APITimeoutError:
            logger.warning("OpenAI timeout for user %s", user_id)
            await update.message.reply_text(
                "Запрос к OpenAI превысил время ожидания. Попробуйте ещё раз."
            )
        except APIError as e:
            logger.error("OpenAI API error for user %s: %s", user_id, e)
            await update.message.reply_text(f"Ошибка OpenAI API: {e.message}")
        except Exception as e:
            logger.exception("Unexpected error for user %s: %s", user_id, e)
            await update.message.reply_text(
                "Произошла непредвиденная ошибка. Попробуйте позже."
            )
    
    async def error_handler(self, update: object, context: ContextTypes.DEFAULT_TYPE):
        logger.error("Exception while handling an update:", exc_info=context.error)
    
    def run(self):
        self.app = (
            ApplicationBuilder()
            .token(self.token)
            .concurrent_updates(True)
            .build()
        )
        
        self.app.add_handler(CommandHandler("start", self.start_command))
        self.app.add_handler(CommandHandler("clear", self.clear_command))
        self.app.add_handler(CommandHandler("help", self.help_command))
        self.app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_message))
        self.app.add_error_handler(self.error_handler)
        
        logger.info("Bot started with model=%s, max_history=%d", self.model, MAX_HISTORY)
        self.app.run_polling(drop_pending_updates=True)


def main():
    bot = TelegramBot(TELEGRAM_BOT_TOKEN, OPENAI_MODEL)
    bot.run()


if __name__ == "__main__":
    main()